# ==========================================================
# TriFusion-XAI v2
# Deployment artifact loader
# ==========================================================

import json
from pathlib import Path

import joblib
import streamlit as st


CURRENT_DIR = Path(__file__).resolve()
STREAMLIT_DIR = CURRENT_DIR.parents[1]
PROJECT_ROOT = STREAMLIT_DIR.parent

CONFIG_DIR = PROJECT_ROOT / "configs"
DEPLOYMENT_MODEL_DIR = PROJECT_ROOT / "models" / "deployment"
PREPROCESSING_DIR = DEPLOYMENT_MODEL_DIR / "preprocessing"
XGBOOST_DIR = DEPLOYMENT_MODEL_DIR / "xgboost"
FUSION_DIR = DEPLOYMENT_MODEL_DIR / "late_fusion"
RESULTS_DIR = PROJECT_ROOT / "results" / "deployment_v2"


def _load_joblib(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing deployment artifact: {path}. "
            "Run the v2 training workflow before opening Streamlit."
        )
    return joblib.load(path)


@st.cache_data
def load_selected_features():
    config_path = CONFIG_DIR / "selected_features.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing selected features config: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_models():
    return {
        "clinical": _load_joblib(XGBOOST_DIR / "clinical_xgboost.pkl"),
        "laboratory": _load_joblib(XGBOOST_DIR / "laboratory_xgboost.pkl"),
        "lifestyle": _load_joblib(XGBOOST_DIR / "lifestyle_xgboost.pkl"),
        "fusion": _load_joblib(FUSION_DIR / "late_fusion.pkl"),
    }


@st.cache_resource
def load_preprocessing_artifacts():
    artifacts = {}
    for modality in ["clinical", "laboratory", "lifestyle"]:
        metadata = _load_joblib(PREPROCESSING_DIR / f"{modality}_preprocessing_metadata.pkl")
        artifacts[modality] = {
            "metadata": metadata,
            "numeric_imputer": _load_joblib(PREPROCESSING_DIR / f"{modality}_numeric_imputer.pkl"),
            "scaler": _load_joblib(PREPROCESSING_DIR / f"{modality}_scaler.pkl"),
        }

        categorical_path = PREPROCESSING_DIR / f"{modality}_categorical_imputer.pkl"
        encoders_path = PREPROCESSING_DIR / f"{modality}_label_encoders.pkl"
        if categorical_path.exists():
            artifacts[modality]["categorical_imputer"] = _load_joblib(categorical_path)
        if encoders_path.exists():
            artifacts[modality]["label_encoders"] = _load_joblib(encoders_path)

    return artifacts
