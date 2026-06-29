"""
Baseline model training for TriFusion-XAI project.
Trains Logistic Regression, Decision Tree, and Random Forest models
on each modality (Clinical, Laboratory, Lifestyle) using NHANES 2017-2020 data.
"""

import pandas as pd
import numpy as np
import os
import sys
import json
from typing import Dict, List, Tuple, Any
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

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

    # Convert target column"]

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

def train_and_evaluate_model(model, X_train, X_test, y_train, y_test, model_name: str) -> dict:
    """
    Train a model and evaluate its performance.

    Args:
        model: Scikit-learn model instance
        X_train, X_test: Training and test features
        y_train, y_test: Training and test targets
        model_name: Name of the model for reporting

    Returns:
        Dictionary of evaluation metrics
    """
    # Convert target to binary for diabetes prediction (1 = diabetes, 0 = no diabetes)
    # DIQ010 values: 1=Yes, 2=No, 3=Borderline, 9=Don't know, NaN=Missing
    def convert_to_binary(y_series):
        # Convert to numeric, coercing errors to NaN
        y_numeric = pd.to_numeric(y_series, errors='coerce')
        # Map to binary: 1.0 -> 1 (diabetes), everything else -> 0 (no diabetes)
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
        }, model

    # Train the model
    model.fit(X_train, y_train_binary)

    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    # Calculate metrics using binary averaging
    metrics = {
        'accuracy': accuracy_score(y_test_binary, y_pred),
        'precision': precision_score(y_test_binary, y_pred, zero_division=0),
        'recall': recall_score(y_test_binary, y_pred, zero_division=0),
        'f1': f1_score(y_test_binary, y_pred, zero_division=0)
    }

    # Add ROC-AUC if probabilities are available
    if y_pred_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_test_binary, y_pred_proba)
        except ValueError:
            # This can happen if only one class is present in y_test
            metrics['roc_auc'] = 0.0
    else:
        metrics['roc_auc'] = 0.0

    return metrics, model

def main():
    """Main training function."""
    print("=" * 60)
    print("TRIFUSION-XAI BASELINE MODEL TRAINING")
    print("=" * 60)

    # Create directories if they don't exist
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # Define modalities
    modalities = ['clinical', 'laboratory', 'lifestyle']

    # Define train-test splits to evaluate
    splits = [0.5, 0.3, 0.25, 0.2, 0.1]  # test sizes
    split_names = ['50-50', '70-30', '75-25', '80-20', '90-10']  # Use hyphens for Windows compatibility

    # Define models to train
    models_config = {
        'LogisticRegression': LogisticRegression(random_state=config.RANDOM_SEED, max_iter=1000),
        'DecisionTree': DecisionTreeClassifier(random_state=config.RANDOM_SEED),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_SEED)
    }

    # Store all results
    all_results = {}

    # Train models for each modality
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

        # Train and evaluate each model for each split
        for model_name, model_instance in models_config.items():
            print(f"\n  Training {model_name}...")
            all_results[modality][model_name] = {}

            for i, (test_size, split_name) in enumerate(zip(splits, split_names)):
                print(f"    Split {split_name} (test size: {test_size})", end=" ")

                # Split the data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=config.RANDOM_SEED, stratify=y
                )

                # Create a fresh model instance for each split
                if model_name == 'LogisticRegression':
                    model = LogisticRegression(random_state=config.RANDOM_SEED, max_iter=1000)
                elif model_name == 'DecisionTree':
                    model = DecisionTreeClassifier(random_state=config.RANDOM_SEED)
                else:  # RandomForest
                    model = RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_SEED)

                # Train and evaluate
                try:
                    metrics, trained_model = train_and_evaluate_model(
                        model, X_train, X_test, y_train, y_test, model_name
                    )

                    # Store results
                    all_results[modality][model_name][split_name] = metrics

                    # Save the model
                    model_dir = os.path.join(config.MODELS_DIR, modality)
                    os.makedirs(model_dir, exist_ok=True)
                    model_filename = f"{model_name}_{split_name}.joblib"
                    model_path = os.path.join(model_dir, model_filename)
                    joblib.dump(trained_model, model_path)

                    # Print key metrics
                    print(f"- Acc: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}", end="")
                    if 'roc_auc' in metrics and metrics['roc_auc'] > 0:
                        print(f", AUC: {metrics['roc_auc']:.3f}")
                    else:
                        print()

                except Exception as e:
                    print(f"Error: {e}")
                    # Store zero metrics for failed runs
                    all_results[modality][model_name][split_name] = {
                        'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                    }

    # Save results to JSON
    results_file = os.path.join(config.RESULTS_DIR, 'baseline_model_results.json')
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
    print(f"TRAINING COMPLETE")
    print(f"Results saved to: {results_file}")
    print(f"Models saved to: {config.MODELS_DIR}")
    print(f"{'='*60}")

    # Print summary of best results
    print("\nSUMMARY OF BEST RESULTS BY MODALITY:")
    print("-" * 50)
    for modality in modalities:
        if modality not in all_results:
            continue
        print(f"\n{modality.upper()}:")
        best_f1 = 0
        best_model = ""
        best_split = ""

        for model_name in models_config.keys():
            if model_name not in all_results[modality]:
                continue
            for split_name in split_names:
                if split_name in all_results[modality][model_name]:
                    f1_score = all_results[modality][model_name][split_name]['f1']
                    if f1_score > best_f1:
                        best_f1 = f1_score
                        best_model = model_name
                        best_split = split_name

        if best_model:
            print(f"  Best: {best_model} ({best_split}) - F1: {best_f1:.3f}")
        else:
            print(f"  No successful runs")

if __name__ == "__main__":
    main()