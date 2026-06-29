"""
Late-fusion stacking with logistic regression meta-learner for TriFusion-XAI project.
Loads pre-trained base models from each modality, generates predictions,
and trains a logistic regression meta-learner on the stacked predictions.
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
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
from typing import Dict, List, Tuple, Any, Optional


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
        print(f"Removed {n_removed} samples with invalid target values with invalid target values")
        X = X[valid_mask]
        y = y[valid_mask]

    print(f"{modality.capitalize()} modality: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution (binary): {y.value_counts().to_dict()}")

    return X, y


def load_base_models(modality: str, split_name: str) -> dict:
    """
    Load pre-trained base models for a given modality and split.

    Args:
        modality: One of 'clinical', 'laboratory', or 'lifestyle'
        split_name: Train-test split identifier (e.g., '50-50', '70-30', etc.)

    Returns:
        Dictionary of loaded models
    """
    models = {}
    model_dir = os.path.join(config.MODELS_DIR)

    # Try to load from baseline models first
    baseline_dir = os.path.join(model_dir, modality)
    if os.path.exists(baseline_dir):
        model_files = {
            'LogisticRegression': f'LogisticRegression_{split_name}.joblib',
            'DecisionTree': f'DecisionTree_{split_name}.joblib',
            'RandomForest': f'RandomForest_{split_name}.joblib'
        }

        for model_name, filename in model_files.items():
            model_path = os.path.join(baseline_dir, filename)
            if os.path.exists(model_path):
                try:
                    models[model_name] = joblib.load(model_path)
                    print(f"Loaded {model_name} for {modality} {split_name}")
                except Exception as e:
                    print(f"Warning: Could not load {model_name} for {modality} {split_name}: {e}")

    # Try to load from XGBoost models if available
    xgboost_dir = os.path.join(model_dir, 'xgboost', modality)
    if os.path.exists(xgboost_dir):
        xgb_filename = f'xgboost_{split_name}.joblib'
        xgb_path = os.path.join(xgboost_dir, xgb_filename)
        if os.path.exists(xgb_path):
            try:
                models['XGBoost'] = joblib.load(xgb_path)
                print(f"Loaded XGBoost for {modality} {split_name}")
            except Exception as e:
                print(f"Warning: Could not load XGBoost for {modality} {split_name}: {e}")

    return models


def generate_base_model_predictions(models: dict, X: pd.DataFrame) -> np.ndarray:
    """
    Generate predictions from all base models and stack them as features.

    Args:
        models: Dictionary of trained models
        X: Feature matrix

    Returns:
        Array of shape (n_samples, n_models) containing model predictions
    """
    predictions = []
    model_names = []

    for model_name, model in models.items():
        try:
            # Get prediction probabilities for positive class
            if hasattr(model, 'predict_proba'):
                pred_proba = model.predict_proba(X)[:, 1]
                predictions.append(pred_proba)
                model_names.append(model_name)
                print(f"  Generated predictions from {model_name}")
            else:
                # For models without predict_proba, use binary predictions
                pred = model.predict(X).astype(float)
                predictions.append(pred)
                model_names.append(model_name)
                print(f"  Generated predictions from {model_name} (using predict)")
        except Exception as e:
            print(f"Warning: Could not generate predictions from {model_name}: {e}")

    if not predictions:
        raise ValueError("No valid predictions generated from base models")

    # Stack predictions as columns
    stacked_predictions = np.column_stack(predictions)
    print(f"  Stacked predictions shape: {stacked_predictions.shape} (models: {model_names})")

    return stacked_predictions


def train_meta_learner(X_meta: np.ndarray, y: pd.Series) -> LogisticRegression:
    """
    Train logistic regression meta-learner on stacked predictions.

    Args:
        X_meta: Stacked predictions from base models (n_samples, n_models)
        y: Target values

    Returns:
        Trained LogisticRegression model
    """
    # Convert target to binary
    def convert_to_binary(y_series):
        y_numeric = pd.to_numeric(y_series, errors='coerce')
        return (y_numeric == 1.0).astype(int)

    y_binary = convert_to_binary(y)

    # Check if we have both classes
    if len(y_binary.unique()) < 2:
        raise ValueError("Only one class present in target data")

    # Train logistic regression
    meta_learner = LogisticRegression(random_state=config.RANDOM_SEED, max_iter=1000)
    meta_learner.fit(X_meta, y_binary)

    return meta_learner


def evaluate_model(model, X: np.ndarray, y: pd.Series) -> dict:
    """
    Evaluate a model's performance.

    Args:
        model: Trained model
        X: Feature matrix
        y: Target values

    Returns:
        Dictionary of evaluation metrics
    """
    # Convert target to binary
    def convert_to_binary(y_series):
        y_numeric = pd.to_numeric(y_series, errors='coerce')
        return (y_numeric == 1.0).astype(int)

    y_binary = convert_to_binary(y)

    # Make predictions
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_binary, y_pred),
        'precision': precision_score(y_binary, y_pred, zero_division=0),
        'recall': recall_score(y_binary, y_pred, zero_division=0),
        'f1': f1_score(y_binary, y_pred, zero_division=0)
    }

    # Add ROC-AUC if probabilities are available
    if y_pred_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_binary, y_pred_proba)
        except:
            metrics['roc_auc'] = 0.0
    else:
        metrics['roc_auc'] = 0.0

    return metrics


def main():
    """Main function for late-fusion stacking."""
    print("=" * 60)
    print("TRIFUSION-XAI LATE-FUSION STACKING")
    print("=" * 60)

    # Create directories if they don't exist
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(config.MODELS_DIR, 'fusion'), exist_ok=True)

    # Define modalities
    modalities = ['clinical', 'laboratory', 'lifestyle']

    # Define train-test splits to evaluate (same as baseline)
    splits = [0.5, 0.3, 0.25, 0.2, 0.1]  # test sizes
    split_names = ['50-50', '70-30', '75-25', '80-20', '90-10']  # Use hyphens for Windows compatibility

    # Store all results
    all_results = {}

    # Process each modality
    for modality in modalities:
        print(f"\n{'='*20} Processing {modality.upper()} modality {'='*20}")

        # Load and prepare data
        try:
            X, y = load_and_prepare_data(modality)
        except Exception as e:
            print(f"Error loading {modality} data: {e}")
            continue

        # Initialize results for this modality
        all_results[modality] = {}

        # Process each split
        for i, (test_size, split_name) in enumerate(zip(splits, split_names)):
            print(f"\n  Processing split {split_name} (test size: {test_size})", end=" ")

            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=config.RANDOM_SEED, stratify=y
            )

            # Load base models for this modality and split
            print(f"Loading base models...", end=" ")
            base_models = load_base_models(modality, split_name)

            if not base_models:
                print("No base models found!")
                # Store zero metrics
                all_results[modality][split_name] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }
                continue

            print(f"Loaded {len(base_models)} models")

            # Generate predictions from base models for training set
            print("  Generating training predictions...")
            try:
                X_train_meta = generate_base_model_predictions(base_models, X_train)
            except Exception as e:
                print(f"  Error generating training predictions: {e}")
                all_results[modality][split_name] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }
                continue

            # Generate predictions from base models for test set
            print("  Generating test predictions...")
            try:
                X_test_meta = generate_base_model_predictions(base_models, X_test)
            except Exception as e:
                print(f"  Error generating test predictions: {e}")
                all_results[modality][split_name] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }
                continue

            # Train meta-learner
            print("  Training meta-learner...")
            try:
                meta_learner = train_meta_learner(X_train_meta, y_train)
            except Exception as e:
                print(f"  Error training meta-learner: {e}")
                all_results[modality][split_name] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }
                continue

            # Evaluate meta-learner
            print("  Evaluating meta-learner...")
            try:
                metrics = evaluate_model(meta_learner, X_test_meta, y_test)
                all_results[modality][split_name] = metrics

                # Save the meta-learner model
                model_dir = os.path.join(config.MODELS_DIR, 'fusion', modality)
                os.makedirs(model_dir, exist_ok=True)
                model_filename = f"fusion_{split_name}.joblib"
                model_path = os.path.join(model_dir, model_filename)
                joblib.dump(meta_learner, model_path)

                # Print key metrics
                print(f"    - Acc: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}, AUC: {metrics['roc_auc']:.3f}")

            except Exception as e:
                print(f"  Error evaluating meta-learner: {e}")
                all_results[modality][split_name] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }

    # Save results to JSON
    results_file = os.path.join(config.RESULTS_DIR, 'fusion_results.json')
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
    print(f"FUSION TRAINING COMPLETE")
    print(f"Results saved to: {results_file}")
    print(f"Models saved to: {os.path.join(config.MODELS_DIR, 'fusion')}")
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