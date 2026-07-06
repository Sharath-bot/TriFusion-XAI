"""Deployment-consistent v2 pipeline for TriFusion-XAI.

This module intentionally keeps v2 artifacts in deployment-specific folders:

- data/processed_v2_deployment
- models/deployment/preprocessing
- models/deployment/xgboost
- models/deployment/late_fusion
- results/deployment_v2

The original notebooks, processed data, models, and Streamlit app are not
modified by this pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:
    import optuna
except Exception:  # pragma: no cover - handled at runtime with a clear error.
    optuna = None

try:
    from imblearn.over_sampling import SMOTE
except Exception:  # pragma: no cover - handled at runtime with a clear error.
    SMOTE = None


warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_v2_deployment"
DEPLOYMENT_MODELS_DIR = PROJECT_ROOT / "models" / "deployment"
PREPROCESSING_DIR = DEPLOYMENT_MODELS_DIR / "preprocessing"
XGBOOST_MODEL_DIR = DEPLOYMENT_MODELS_DIR / "xgboost"
FUSION_MODEL_DIR = DEPLOYMENT_MODELS_DIR / "late_fusion"
RESULTS_DIR = PROJECT_ROOT / "results" / "deployment_v2"

RANDOM_STATE = 42
TARGET_COLUMN = "DIQ010"

FEATURE_GROUPS: dict[str, list[str]] = {
    "clinical": [
        "RIDAGEYR",
        "RIAGENDR",
        "BMXHT",
        "BMXWT",
        "BMXBMI",
        "BMXWAIST",
        "BPXOSY1",
        "BPXODI1",
    ],
    "laboratory": [
        "LBXGH",
        "LBXGLU",
        "LBXTC",
        "LBDHDD",
        "LBXTR",
        "LBDLDL",
    ],
    "lifestyle": [
        "SMQ020",
        "PAQ605",
        "PAQ620",
        "ALQ121",
        "ALQ130",
        "SLD012",
        "DBQ700",
        "DBQ197",
    ],
}

SPLITS: dict[str, float] = {
    "80_20": 0.20,
    "70_30": 0.30,
    "60_40": 0.40,
}


@dataclass(frozen=True)
class ProcessedModality:
    modality: str
    data: pd.DataFrame
    feature_columns: list[str]


def _ensure_dirs() -> None:
    for path in [
        PROCESSED_DIR,
        PREPROCESSING_DIR,
        XGBOOST_MODEL_DIR,
        FUSION_MODEL_DIR,
        RESULTS_DIR / "baseline",
        RESULTS_DIR / "xgboost",
        RESULTS_DIR / "late_fusion",
        RESULTS_DIR / "shap",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def _xpt_files(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Raw data directory not found: {directory}")
    files = sorted(path for path in directory.iterdir() if path.suffix.lower() == ".xpt")
    if not files:
        raise FileNotFoundError(f"No XPT files found in: {directory}")
    return files


def _table_key(path: Path) -> str:
    stem = path.stem.upper()
    if "_" not in stem:
        return stem
    base, suffix = stem.rsplit("_", 1)
    if len(suffix) == 1 and suffix.isalpha():
        return base
    return stem


def _read_xpt(path: Path) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport", encoding="utf-8")
    df.columns = [str(col).upper() for col in df.columns]
    if "SEQN" not in df.columns:
        raise ValueError(f"{path.name} does not contain SEQN")
    return df


def _load_modality_tables(modality: str) -> dict[str, pd.DataFrame]:
    grouped: dict[str, list[Path]] = {}
    for path in _xpt_files(RAW_DATA_DIR / modality):
        grouped.setdefault(_table_key(path), []).append(path)

    tables: dict[str, pd.DataFrame] = {}
    for key, paths in grouped.items():
        frames = [_read_xpt(path) for path in paths]
        table = pd.concat(frames, ignore_index=True, sort=False)
        table = table.drop_duplicates(subset=["SEQN"], keep="last")
        tables[key] = table
    return tables


def _merge_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not tables:
        raise ValueError("No tables supplied for merge")
    ordered = [tables[key] for key in sorted(tables)]
    return reduce(lambda left, right: left.merge(right, on="SEQN", how="outer"), ordered)


def _load_raw_modalities() -> dict[str, pd.DataFrame]:
    return {
        modality: _merge_tables(_load_modality_tables(modality))
        for modality in FEATURE_GROUPS
    }


def _coerce_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        numeric = pd.to_numeric(out[column], errors="coerce")
        if numeric.notna().sum() > 0 or out[column].isna().all():
            out[column] = numeric
    return out


def _validate_feature_presence(raw_modalities: dict[str, pd.DataFrame]) -> None:
    missing: dict[str, list[str]] = {}
    for modality, features in FEATURE_GROUPS.items():
        absent = [feature for feature in features if feature not in raw_modalities[modality].columns]
        if absent:
            missing[modality] = absent
    if TARGET_COLUMN not in raw_modalities["clinical"].columns:
        missing["target"] = [TARGET_COLUMN]
    if missing:
        raise ValueError(f"Missing required v2 columns: {missing}")


def _target_frame(clinical_raw: pd.DataFrame) -> pd.DataFrame:
    target = clinical_raw[["SEQN", TARGET_COLUMN]].copy()
    target[TARGET_COLUMN] = pd.to_numeric(target[TARGET_COLUMN], errors="coerce")
    target = target[target[TARGET_COLUMN].isin([1, 2])].copy()
    target["Target"] = target[TARGET_COLUMN].map({1: 1, 2: 0}).astype(int)
    return target[["SEQN", "Target"]]


def _common_seqn(raw_modalities: dict[str, pd.DataFrame], target: pd.DataFrame) -> set[float]:
    common = set(target["SEQN"])
    for modality in FEATURE_GROUPS:
        common &= set(raw_modalities[modality]["SEQN"])
    return common


def _fit_transform_modality(
    modality: str,
    raw_df: pd.DataFrame,
    common_seqn: set[float],
) -> ProcessedModality:
    feature_columns = FEATURE_GROUPS[modality]
    df = raw_df[["SEQN", *feature_columns]].copy()
    df = df[df["SEQN"].isin(common_seqn)].drop_duplicates("SEQN").sort_values("SEQN")
    df = _coerce_features(df, feature_columns)

    X = df[feature_columns].copy()
    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    numeric_imputer = SimpleImputer(strategy="mean", keep_empty_features=True)
    categorical_imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    label_encoders: dict[str, LabelEncoder] = {}

    transformed = pd.DataFrame(index=X.index)
    if numeric_columns:
        transformed[numeric_columns] = numeric_imputer.fit_transform(X[numeric_columns])
    if categorical_columns:
        imputed = categorical_imputer.fit_transform(X[categorical_columns])
        imputed_df = pd.DataFrame(imputed, columns=categorical_columns, index=X.index)
        for column in categorical_columns:
            encoder = LabelEncoder()
            transformed[column] = encoder.fit_transform(imputed_df[column].astype(str))
            label_encoders[column] = encoder

    transformed = transformed[feature_columns].astype(float)

    scaler = MinMaxScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(transformed),
        columns=feature_columns,
        index=transformed.index,
    )
    processed = pd.concat([df[["SEQN"]].reset_index(drop=True), scaled.reset_index(drop=True)], axis=1)

    joblib.dump(numeric_imputer, PREPROCESSING_DIR / f"{modality}_numeric_imputer.pkl")
    if categorical_columns:
        joblib.dump(categorical_imputer, PREPROCESSING_DIR / f"{modality}_categorical_imputer.pkl")
        joblib.dump(label_encoders, PREPROCESSING_DIR / f"{modality}_label_encoders.pkl")
    joblib.dump(scaler, PREPROCESSING_DIR / f"{modality}_scaler.pkl")
    joblib.dump(
        {
            "modality": modality,
            "feature_columns": feature_columns,
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "scaler_path": str(PREPROCESSING_DIR / f"{modality}_scaler.pkl"),
        },
        PREPROCESSING_DIR / f"{modality}_preprocessing_metadata.pkl",
    )

    if getattr(scaler, "n_features_in_", None) != len(feature_columns):
        raise AssertionError(f"{modality} scaler has the wrong feature count")

    return ProcessedModality(modality=modality, data=processed, feature_columns=feature_columns)


def run_preprocessing() -> dict[str, Any]:
    """Build deployment-consistent v2 processed CSVs and preprocessing artifacts."""
    _ensure_dirs()
    raw_modalities = _load_raw_modalities()
    _validate_feature_presence(raw_modalities)

    target = _target_frame(raw_modalities["clinical"])
    common_seqn = _common_seqn(raw_modalities, target)
    if not common_seqn:
        raise ValueError("No common SEQN rows across clinical, laboratory, lifestyle, and target")

    target = target[target["SEQN"].isin(common_seqn)].drop_duplicates("SEQN").sort_values("SEQN")
    target.to_csv(PROCESSED_DIR / "y_processed.csv", index=False)

    summary: dict[str, Any] = {
        "project_root": str(PROJECT_ROOT),
        "processed_dir": str(PROCESSED_DIR),
        "preprocessing_dir": str(PREPROCESSING_DIR),
        "target_rows": int(len(target)),
        "target_distribution": {str(k): int(v) for k, v in target["Target"].value_counts().sort_index().items()},
        "modalities": {},
    }

    for modality in FEATURE_GROUPS:
        processed = _fit_transform_modality(modality, raw_modalities[modality], common_seqn)
        output_path = PROCESSED_DIR / f"{modality}_processed.csv"
        processed.data.to_csv(output_path, index=False)
        summary["modalities"][modality] = {
            "rows": int(len(processed.data)),
            "feature_count": len(processed.feature_columns),
            "features": processed.feature_columns,
            "output_path": str(output_path),
            "scaler_path": str(PREPROCESSING_DIR / f"{modality}_scaler.pkl"),
        }

        if len(processed.feature_columns) != len(FEATURE_GROUPS[modality]):
            raise AssertionError(f"{modality} feature count mismatch")
        if set(processed.data["SEQN"]) != set(target["SEQN"]):
            raise AssertionError(f"{modality} SEQN does not align with target")

    (PROCESSED_DIR / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _load_processed_modality(modality: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    path = PROCESSED_DIR / f"{modality}_processed.csv"
    y_path = PROCESSED_DIR / "y_processed.csv"
    if not path.exists() or not y_path.exists():
        run_preprocessing()

    features = pd.read_csv(path)
    y = pd.read_csv(y_path)
    df = features.merge(y, on="SEQN", how="inner").sort_values("SEQN")
    return df[FEATURE_GROUPS[modality]], df["Target"].astype(int), df["SEQN"]


def _require_smote() -> Callable[..., Any]:
    if SMOTE is None:
        raise RuntimeError("imbalanced-learn is required for SMOTE. Install imbalanced-learn first.")
    return SMOTE


def _metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "mcc": matthews_corrcoef(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    else:
        metrics["roc_auc"] = math.nan
    return {key: float(value) for key, value in metrics.items()}


def _predict_proba_or_score(model: Any, X: pd.DataFrame) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    return None


def _baseline_models() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def run_baseline() -> pd.DataFrame:
    """Train baseline models for each modality and split."""
    _ensure_dirs()
    smote_cls = _require_smote()
    rows: list[dict[str, Any]] = []

    for modality in FEATURE_GROUPS:
        X, y, _seqn = _load_processed_modality(modality)
        for split_name, test_size in SPLITS.items():
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=RANDOM_STATE,
                stratify=y,
            )
            smote = smote_cls(random_state=RANDOM_STATE)
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

            for model_name, template in _baseline_models().items():
                model = clone(template)
                started = time.perf_counter()
                model.fit(X_resampled, y_resampled)
                train_seconds = time.perf_counter() - started

                y_pred = model.predict(X_test)
                y_proba = _predict_proba_or_score(model, X_test)
                result = _metrics(y_test, y_pred, y_proba)
                result.update(
                    {
                        "modality": modality,
                        "model": model_name,
                        "split": split_name,
                        "test_size": test_size,
                        "train_rows": int(len(X_train)),
                        "test_rows": int(len(X_test)),
                        "train_seconds": float(train_seconds),
                    }
                )
                rows.append(result)

    results = pd.DataFrame(rows)
    output_dir = RESULTS_DIR / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "baseline_results.csv", index=False)
    results.pivot_table(
        index=["modality", "model"],
        columns="split",
        values=["accuracy", "precision", "recall", "f1", "roc_auc", "specificity", "mcc", "balanced_accuracy"],
    ).to_csv(output_dir / "baseline_comparison_table.csv")
    return results


def _xgboost_params_from_trial(trial: Any) -> dict[str, Any]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }


def _xgboost_objective(X: pd.DataFrame, y: pd.Series, trial: Any) -> float:
    smote_cls = _require_smote()
    params = _xgboost_params_from_trial(trial)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores: list[float] = []
    for train_idx, valid_idx in cv.split(X, y):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
        X_resampled, y_resampled = smote_cls(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
        model = XGBClassifier(**params)
        model.fit(X_resampled, y_resampled)
        proba = model.predict_proba(X_valid)[:, 1]
        scores.append(roc_auc_score(y_valid, proba))
    return float(np.mean(scores))


def run_xgboost_optuna(n_trials: int = 30, timeout: int | None = None) -> pd.DataFrame:
    """Tune and train final XGBoost models for the three modalities."""
    _ensure_dirs()
    if optuna is None:
        raise RuntimeError("Optuna is required for XGBoost tuning. Install optuna first.")
    smote_cls = _require_smote()

    result_rows: list[dict[str, Any]] = []
    best_params_all: dict[str, dict[str, Any]] = {}

    for modality in FEATURE_GROUPS:
        X, y, _seqn = _load_processed_modality(modality)
        study = optuna.create_study(direction="maximize", study_name=f"deployment_v2_{modality}")
        study.optimize(lambda trial: _xgboost_objective(X, y, trial), n_trials=n_trials, timeout=timeout)

        params = _xgboost_params_from_trial(study.best_trial)
        best_params_all[modality] = params

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        X_resampled, y_resampled = smote_cls(random_state=RANDOM_STATE).fit_resample(X_train, y_train)

        model = XGBClassifier(**params)
        model.fit(X_resampled, y_resampled)
        joblib.dump(model, XGBOOST_MODEL_DIR / f"{modality}_xgboost.pkl")

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = _metrics(y_test, y_pred, y_proba)
        metrics.update(
            {
                "modality": modality,
                "best_cv_roc_auc": float(study.best_value),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "n_trials": int(len(study.trials)),
                "model_path": str(XGBOOST_MODEL_DIR / f"{modality}_xgboost.pkl"),
            }
        )
        result_rows.append(metrics)

        importance = pd.DataFrame(
            {
                "feature": FEATURE_GROUPS[modality],
                "importance": model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        importance.to_csv(RESULTS_DIR / "xgboost" / f"{modality}_feature_importance.csv", index=False)

    (RESULTS_DIR / "xgboost" / "best_params.json").write_text(
        json.dumps(best_params_all, indent=2),
        encoding="utf-8",
    )
    results = pd.DataFrame(result_rows)
    results.to_csv(RESULTS_DIR / "xgboost" / "xgboost_results.csv", index=False)
    return results


def _load_xgboost_models() -> dict[str, Any]:
    missing = [
        modality
        for modality in FEATURE_GROUPS
        if not (XGBOOST_MODEL_DIR / f"{modality}_xgboost.pkl").exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing v2 XGBoost models for: {missing}. Run run_xgboost_optuna first.")
    return {
        modality: joblib.load(XGBOOST_MODEL_DIR / f"{modality}_xgboost.pkl")
        for modality in FEATURE_GROUPS
    }


def _aligned_modalities() -> tuple[dict[str, pd.DataFrame], pd.Series, pd.Series]:
    y = pd.read_csv(PROCESSED_DIR / "y_processed.csv")
    seqn = y["SEQN"]
    target = y["Target"].astype(int)
    X_by_modality: dict[str, pd.DataFrame] = {}
    for modality in FEATURE_GROUPS:
        features = pd.read_csv(PROCESSED_DIR / f"{modality}_processed.csv").sort_values("SEQN")
        merged = y[["SEQN"]].merge(features, on="SEQN", how="inner")
        X_by_modality[modality] = merged[FEATURE_GROUPS[modality]]
    return X_by_modality, target, seqn


def run_late_fusion() -> pd.DataFrame:
    """Train logistic-regression late fusion over the three v2 XGBoost probabilities."""
    _ensure_dirs()
    models = _load_xgboost_models()
    X_by_modality, y, seqn = _aligned_modalities()

    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    def probabilities(row_idx: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                f"{modality}_probability": models[modality].predict_proba(X_by_modality[modality].iloc[row_idx])[:, 1]
                for modality in FEATURE_GROUPS
            }
        )

    meta_train = probabilities(train_idx)
    meta_test = probabilities(test_idx)
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    meta_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    meta_model.fit(meta_train, y_train)
    joblib.dump(meta_model, FUSION_MODEL_DIR / "late_fusion.pkl")

    y_pred = meta_model.predict(meta_test)
    y_proba = meta_model.predict_proba(meta_test)[:, 1]
    results = pd.DataFrame(
        [
            {
                **_metrics(y_test, y_pred, y_proba),
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "model_path": str(FUSION_MODEL_DIR / "late_fusion.pkl"),
            }
        ]
    )
    results.to_csv(RESULTS_DIR / "late_fusion" / "late_fusion_results.csv", index=False)

    predictions = meta_test.copy()
    predictions.insert(0, "SEQN", seqn.iloc[test_idx].to_numpy())
    predictions["Target"] = y_test.to_numpy()
    predictions["late_fusion_probability"] = y_proba
    predictions["late_fusion_prediction"] = y_pred
    predictions.to_csv(RESULTS_DIR / "late_fusion" / "fusion_predictions.csv", index=False)
    return results


def run_shap(max_samples: int = 500) -> dict[str, pd.DataFrame]:
    """Generate SHAP feature importance CSVs and plots for final v2 XGBoost models."""
    _ensure_dirs()
    import matplotlib.pyplot as plt
    import shap

    models = _load_xgboost_models()
    outputs: dict[str, pd.DataFrame] = {}

    for modality, model in models.items():
        X, _y, _seqn = _load_processed_modality(modality)
        X_sample = X.sample(n=min(max_samples, len(X)), random_state=RANDOM_STATE)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

        mean_abs = np.abs(shap_values).mean(axis=0)
        importance = pd.DataFrame(
            {
                "feature": FEATURE_GROUPS[modality],
                "mean_abs_shap": mean_abs,
            }
        ).sort_values("mean_abs_shap", ascending=False)
        importance.to_csv(RESULTS_DIR / "shap" / f"{modality}_feature_importance.csv", index=False)
        outputs[modality] = importance

        plt.figure()
        shap.summary_plot(shap_values, X_sample, show=False, plot_type="bar")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "shap" / f"{modality}_shap_bar.png", dpi=200, bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "shap" / f"{modality}_shap_summary.png", dpi=200, bbox_inches="tight")
        plt.close()

    return outputs


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deployment-consistent TriFusion-XAI v2 workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("preprocess")
    subparsers.add_parser("baseline")
    xgb_parser = subparsers.add_parser("xgboost")
    xgb_parser.add_argument("--n-trials", type=int, default=30)
    xgb_parser.add_argument("--timeout", type=int, default=None)
    subparsers.add_parser("late-fusion")
    shap_parser = subparsers.add_parser("shap")
    shap_parser.add_argument("--max-samples", type=int, default=500)
    all_parser = subparsers.add_parser("all")
    all_parser.add_argument("--n-trials", type=int, default=30)
    all_parser.add_argument("--timeout", type=int, default=None)
    all_parser.add_argument("--max-shap-samples", type=int, default=500)

    args = parser.parse_args()
    if args.command == "preprocess":
        _print_json(run_preprocessing())
    elif args.command == "baseline":
        print(run_baseline())
    elif args.command == "xgboost":
        print(run_xgboost_optuna(n_trials=args.n_trials, timeout=args.timeout))
    elif args.command == "late-fusion":
        print(run_late_fusion())
    elif args.command == "shap":
        outputs = run_shap(max_samples=args.max_samples)
        _print_json({key: value.to_dict(orient="records") for key, value in outputs.items()})
    elif args.command == "all":
        _print_json(run_preprocessing())
        print(run_baseline())
        print(run_xgboost_optuna(n_trials=args.n_trials, timeout=args.timeout))
        print(run_late_fusion())
        outputs = run_shap(max_samples=args.max_shap_samples)
        _print_json({key: value.to_dict(orient="records") for key, value in outputs.items()})


if __name__ == "__main__":
    main()
