"""
Optimize XGBoost hyperparameters for each modality using Optuna.
Trains XGBoost models with optimized hyperparameters on each modality (Clinical, Laboratory, Lifestyle)
using NHANES 2017-2020 data across multiple train-test splits.
"""

import pandas as pd
import numpy as np
import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

# Get the directory containing this script
current_dir = os.path.dirname(os.path.abspath(__file__))
# Go up one level to get to project root
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

import config
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
import joblib

try:
    import optuna
    from optuna.integration import XGBoostPruningCallback
except ImportError:
    print("Optuna not installed. Installing optuna...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "optuna"])
    import optuna
    from optuna.integration import XGBoostPruningCallback

def load_and_prepare_data(modality: str) -> tuple:
    """
    Load processed modality data and target variable, merge on SEQN using master dataset for alignment.
    Convert target to binary format for diabetes prediction.

    Args:
        modality: One of 'clinical', 'laboratory', or 'lifestyle'

    Returns:
        Tuple of (X, y) where X is features and y is binary target (0/1)
    """
    # Load processed modality data
    modality_file = os.path.join(config.PROCESSED_DATA_DIR, f'{modality}_processed.csv')
    modality_data = pd.read_csv(modality_file)

    # Load master dataset for proper alignment (contains SEQN and target)
    master_file = os.path.join(config.PROCESSED_DATA_DIR, 'master_dataset.csv')
    if not os.path.exists(master_file):
        raise FileNotFoundError(f"Master dataset not found at {master_file}")

    master_data = pd.read_csv(master_file)

    # Extract target column (should be DIQ010)
    target_col = None
    for col in master_data.columns:
        if 'DIQ' in col and '010' in col:
            target_col = col
            break

    if target_col is None:
        # Fallback: assume it's the last column or look for diabetes indicator
        target_col = 'DIQ010' if 'DIQ010' in master_data.columns else None
        if target_col is None:
            raise ValueError("Could not find target column (DIQ010) in master dataset")

    # Check if modality data already contains the target column
    if target_col in modality_data.columns:
        # Modality data already has the target (common for clinical data)
        # Use it directly
        print(f"{modality.capitalize()} modality data already contains target column '{target_col}'")

        # Extract target values
        y_raw = modality_data[target_col]

        # Separate features (exclude SEQN and target column)
        feature_cols = [col for col in modality_data.columns
                       if col not in ['SEQN', target_col]]
        X = modality_data[feature_cols]
    else:
        # Merge modality data with master dataset on SEQN to get target values
        # We only need SEQN and the target column from master
        master_subset = master_data[['SEQN', target_col]].copy()
        merged_data = pd.merge(modality_data, master_subset, on='SEQN', how='inner')

        if len(merged_data) == 0:
            raise ValueError(f"No matching SEQN values found between {modality} data and master dataset")

        # Extract target values
        y_raw = merged_data[target_col]

        # Separate features (exclude SEQN and target column)
        feature_cols = [col for col in merged_data.columns
                       if col not in ['SEQN', target_col]]
        X = merged_data[feature_cols]

    # Convert target to binary for diabetes prediction (1 = diabetes, 0 = no diabetes)
    # DIQ010 values: 1=Yes, 2=No, 3=Borderline, 9=Don't know, NaN=Missing
    def convert_to_binary(y_series):
        # Convert to numeric, coercing errors to NaN
        y_numeric = pd.to_numeric(y_series, errors='coerce')
        # Map to binary: 1.0 -> 1 (diabetes), everything else -> 0 (no diabetes)
        # We treat 2 (No), 3 (Borderline), 9 (Don't know), and NaN as 0 (no diabetes)
        return (y_numeric == 1.0).astype(int)

    y = convert_to_binary(y_raw)

    # Remove samples where target became NaN after conversion (shouldn't happen with our logic, but safe)
    valid_mask = ~y.isna()
    if not valid_mask.all():
        n_removed = (~valid_mask).sum()
        print(f"Removed {n_removed} samples with invalid target values")
        X = X[valid_mask]
        y = y[valid_mask]

    print(f"{modality.capitalize()} modality: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution (binary): {y.value_counts().to_dict()}")

    return X, y

def objective_xgboost(trial, X_train, y_train):
    """
    Objective function for Optuna to optimize XGBoost hyperparameters.
    Uses cross-validation to evaluate AUC.

    Args:
        trial: Optuna trial object
        X_train: Training features
        y_train: Training target

    Returns:
        Mean cross-validation AUC score (to be maximized)
    """
    param = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "booster": "gbtree",
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
        "n_jobs": -1,
        "random_state": config.RANDOM_SEED,
    }

    # Create XGBoost classifier
    model = xgb.XGBClassifier(**param)

    # Perform cross-validation (3-fold) and return mean AUC
    try:
        scores = cross_val_score(model, X_train, y_train, cv=3, scoring='roc_auc')
        return scores.mean()
    except Exception as e:
        print(f"Error in trial: {e}")
        return 0.0  # Return poor score if error occurs

def train_and_evaluate_model(model, X_train, X_test, y_train, y_test) -> dict:
    """
    Train an XGBoost model and evaluate its performance.

    Args:
        model: XGBoost model instance
        X_train, X_test: Training and test features
        y_train, y_test: Training and test targets

    Returns:
        Dictionary of evaluation metrics
    """
    # Convert target to binary for diabetes prediction (1 = diabetes, 0 = no diabetes)
    def convert_to_binary(y_series):
        y_numeric = pd.to_numeric(y_series, errors='coerce')
        return (y_numeric == 1.0).astype(int)

    y_train_binary = convert_to_binary(y_train)
    y_test_binary = convert_to_binary(y_test)

    # Check if we have both classes in the training data
    if len(y_train_binary.unique()) < 2:
        # If only one class present, return zero metrics
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'roc_auc': 0.0
        }

    # Train the model
    model.fit(X_train, y_train_binary)

    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test_binary, y_pred),
        'precision': precision_score(y_test_binary, y_pred, zero_division=0),
        'recall': recall_score(y_test_binary, y_pred, zero_division=0),
        'f1': f1_score(y_test_binary, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test_binary, y_pred_proba)
    }

    return metrics

def main():
    """Main optimization function."""
    print("=" * 60)
    print("TRIFUSION-XAI XGBOOST HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)

    # Create directories if they don't exist
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(config.MODELS_DIR, 'xgboost'), exist_ok=True)

    # Define modalities
    modalities = ['clinical', 'laboratory', 'lifestyle']

    # Define train-test splits to evaluate (same as baseline)
    splits = [0.5, 0.3, 0.25, 0.2, 0.1]  # test sizes
    split_names = ['50-50', '70-30', '75-25', '80-20', '90-10']  # Use hyphens for Windows compatibility

    # Store all results
    all_results = {}

    # Optimize hyperparameters for each modality using a dedicated tuning set
    for modality in modalities:
        print(f"\n{'='*20} Optimizing {modality.upper()} modality {'='*20}")

        # Load and prepare data
        try:
            X, y = load_and_prepare_data(modality)
        except Exception as e:
            print(f"Error loading {modality} data: {e}")
            continue

        # Split data for hyperparameter tuning (80% for tuning, 20% held out as final check)
        X_temp, X_holdout, y_temp, y_holdout = train_test_split(
            X, y, test_size=0.2, random_state=config.RANDOM_SEED, stratify=y
        )
        print(f"Using {len(X_temp)} samples for hyperparameter tuning, {len(X_holdout)} for holdout validation")

        # Create Optuna study
        study_name = f"xgboost_{modality}"
        storage_name = f"sqlite:///{study_name}.db"
        try:
            study = optuna.create_study(
                study_name=study_name,
                storage=storage_name,
                load_if_exists=True,
                direction="maximize"  # We want to maximize AUC
            )
        except Exception as e:
            print(f"Error creating study: {e}")
            study = optuna.create_study(direction="maximize")

        # Define objective function with the training data for tuning
        def objective(trial):
            return objective_xgboost(trial, X_temp, y_temp)

        # Optimize
        print(f"Starting optimization for {modality}...")
        try:
            study.optimize(objective, n_trials=50, timeout=300)  # 50 trials or 5 minutes max
        except Exception as e:
            print(f"Optimization failed: {e}")
            # Use default parameters if optimization fails
            best_params = {
                "objective": "binary:logistic",
                "eval_metric": "auc",
                "booster": "gbtree",
                "max_depth": 6,
                "learning_rate": 0.1,
                "n_estimators": 100,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "gamma": 0,
                "reg_alpha": 0,
                "reg_lambda": 1,
                "n_jobs": -1,
                "random_state": config.RANDOM_SEED,
            }
        else:
            best_params = study.best_params
            # Add fixed parameters
            best_params.update({
                "objective": "binary:logistic",
                "eval_metric": "auc",
                "booster": "gbtree",
                "n_jobs": -1,
                "random_state": config.RANDOM_SEED,
            })
            print(f"Best trial AUC: {study.best_value:.4f}")
            print(f"Best params: {best_params}")

        # Evaluate on holdout set to check for overfitting (optional)
        try:
            holdout_model = xgb.XGBClassifier(**best_params)
            holdout_model.fit(X_temp, y_temp)
            y_holdout_pred = holdout_model.predict(X_holdout)
            y_holdout_proba = holdout_model.predict_proba(X_holdout)[:, 1]
            y_holdout_binary = (pd.to_numeric(y_holdout, errors='coerce') == 1.0).astype(int)
            holdout_auc = roc_auc_score(y_holdout_binary, y_holdout_proba)
            print(f"Holdout set AUC: {holdout_auc:.4f}")
        except Exception as e:
            print(f"Could not evaluate on holdout set: {e}")

        # Initialize results for this modality
        all_results[modality] = {}

        # Train and evaluate the best model for each split
        for i, (test_size, split_name) in enumerate(zip(splits, split_names)):
            print(f"\n  Training with best parameters for split {split_name} (test size: {test_size})", end=" ")

            # Split the data according to the current split ratio
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=config.RANDOM_SEED, stratify=y
            )

            # Create model with best hyperparameters
            model = xgb.XGBClassifier(**best_params)

            # Train and evaluate
            try:
                metrics = train_and_evaluate_model(model, X_train, X_test, y_train, y_test)
                # Store results
                all_results[modality][split_name] = metrics

                # Save the model
                model_dir = os.path.join(config.MODELS_DIR, 'xgboost', modality)
                os.makedirs(model_dir, exist_ok=True)
                model_filename = f"xgboost_{split_name}.joblib"
                model_path = os.path.join(model_dir, model_filename)
                joblib.dump(model, model_path)

                # Print key metrics
                print(f"- Acc: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}, AUC: {metrics['roc_auc']:.3f}")
            except Exception as e:
                print(f"Error: {e}")
                # Store zero metrics for failed runs
                all_results[modality][split_name] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }

        # Save best hyperparameters for this modality
        params_file = os.path.join(config.RESULTS_DIR, 'xgboost_best_hyperparameters.json')
        if os.path.exists(params_file):
            with open(params_file, 'r') as f:
                params_data = json.load(f)
        else:
            params_data = {}
        params_data[modality] = best_params
        with open(params_file, 'w') as f:
            json.dump(params_data, f, indent=2)

    # Save results to JSON
    results_file = os.path.join(config.RESULTS_DIR, 'xgboost_results.json')
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    serializable_results = convert_to_serializable(all_results)
    with open(results_file, 'w') as f:
        json.dump(serializable_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"OPTIMIZATION COMPLETE")
    print(f"Results saved to: {results_file}")
    print(f"Best hyperparameters saved to: {os.path.join(config.RESULTS_DIR, 'xgboost_best_hyperparameters.json')}")
    print(f"Models saved to: {os.path.join(config.MODELS_DIR, 'xgboost')}")
    print(f"{'='*60}")

    # Print summary of best results
    print("\nSUMMARY OF BEST RESULTS BY MODALITY:")
    print("-" * 50)
    for modality in modalities:
        if modality not in all_results:
            continue
        print(f"\n{modality.upper()}:")
        best_f1 = 0
        best_split = ""

        for split_name in split_names:
            if split_name in all_results[modality]:
                f1_score = all_results[modality][split_name]['f1']
                if f1_score > best_f1:
                    best_f1 = f1_score
                    best_split = split_name

        if best_split:
            print(f"  Best split: {best_split} - F1: {best_f1:.3f}")
        else:
            print(f"  No successful runs")

if __name__ == "__main__":
    main()