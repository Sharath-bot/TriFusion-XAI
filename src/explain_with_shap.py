"""
SHAP explainability for TriFusion-XAI project.
Provides model interpretation using SHAP (SHapley Additive exPlanations) values
for baseline, XGBoost, and fusion models.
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
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional
import itertools

# Try to import SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "shap"])
    import shap
    SHAP_AVAILABLE = True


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


def load_model(model_path: str):
    """
    Load a trained model from file.

    Args:
        model_path: Path to the model file

    Returns:
        Loaded model object
    """
    try:
        return joblib.load(model_path)
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        return None


def load_base_models_for_modality_split(modality: str, split_name: str) -> dict:
    """
    Load base models needed for fusion model explanation.

    Args:
        modality: One of 'clinical', 'laboratory', or 'lifestyle'
        split_name: Train-test split identifier (e.g., '50-50', '70-30', etc.)

    Returns:
        Dictionary of loaded base models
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
            model = load_model(model_path)
            if model is not None:
                models[model_name] = model

    # Try to load from XGBoost models if available
    xgboost_dir = os.path.join(model_dir, 'xgboost', modality)
    if os.path.exists(xgboost_dir):
        xgb_filename = f'xgboost_{split_name}.joblib'
        xgb_path = os.path.join(xgboost_dir, xgb_filename)
        xgb_model = load_model(xgb_path)
        if xgb_model is not None:
            models['XGBoost'] = xgb_model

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
            else:
                # For models without predict_proba, use binary predictions
                pred = model.predict(X).astype(float)
                predictions.append(pred)
                model_names.append(model_name)
        except Exception as e:
            print(f"Warning: Could not generate predictions from {model_name}: {e}")

    if not predictions:
        raise ValueError("No valid predictions generated from base models")

    # Stack predictions as columns
    stacked_predictions = np.column_stack(predictions)
    return stacked_predictions


def explain_model_with_shap(model, X: pd.DataFrame, model_name: str, feature_names: list,
                           is_fusion: bool = False, base_models: dict = None) -> dict:
    """
    Explain a model using SHAP values.

    Args:
        model: Trained model to explain
        X: Feature matrix
        model_name: Name of the model
        feature_names: List of feature names
        is_fusion: Whether this is a fusion model
        base_models: Dictionary of base models (needed for fusion)

    Returns:
        Dictionary containing SHAP values and expected value
    """
    if not SHAP_AVAILABLE:
        return {"error": "SHAP not available"}

    if model is None:
        return {"error": "Model is None"}

    try:
        # For fusion models, we need to transform the input data
        if is_fusion and base_models is not None:
            X_processed = generate_base_model_predictions(base_models, X)
            # For fusion model, feature names are the base model names
            feature_names_for_shap = list(base_models.keys())
        else:
            X_processed = X
            feature_names_for_shap = feature_names

        # Limit sample size for efficiency (use smaller background for large datasets)
        max_samples = 100
        if len(X_processed) > max_samples:
            # Use a smaller background dataset for efficiency
            background_sample = shap.sample(X_processed, min(50, len(X_processed)))
            test_sample = X_processed[:min(100, len(X_processed))]  # Limit test samples too
        else:
            background_sample = X_processed
            test_sample = X_processed

        # Choose appropriate explainer based on model type
        model_type = str(type(model)).lower()

        # Tree-based models (RandomForest, DecisionTree, XGBoost, GradientBoosting)
        if any(tree_type in model_type for tree_type in ['tree', 'forest', 'gradient', 'xgb']):
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(test_sample)
                expected_value = explainer.expected_value
            except Exception as e:
                # Fallback to KernelExplainer if TreeExplainer fails
                print(f"TreeExplainer failed for {model_name}, falling back to KernelExplainer: {e}")
                explainer = shap.KernelExplainer(
                    model.predict_proba if hasattr(model, 'predict_proba') else model.predict,
                    background_sample
                )
                shap_values = explainer.shap_values(test_sample)
                expected_value = explainer.expected_value

        # Linear models (LogisticRegression, etc.)
        elif any(linear_type in model_type for linear_type in ['linear', 'logistic']):
            try:
                # For linear models with small feature sets, we can use LinearExplainer
                if X.shape[1] < 50:  # Only for relatively small feature sets
                    explainer = shap.LinearExplainer(model, background_sample)
                    shap_values = explainer.shap_values(test_sample)
                    expected_value = explainer.expected_value
                else:
                    # For larger feature sets, use KernelExplainer with limited samples
                    explainer = shap.KernelExplainer(
                        model.predict_proba if hasattr(model, 'predict_proba') else model.predict,
                        background_sample
                    )
                    shap_values = explainer.shap_values(test_sample)
                    expected_value = explainer.expected_value
            except Exception as e:
                # Fallback to KernelExplainer
                print(f"LinearExplainer failed for {model_name}, falling back to KernelExplainer: {e}")
                explainer = shap.KernelExplainer(
                    model.predict_proba if hasattr(model, 'predict_proba') else model.predict,
                    background_sample
                )
                shap_values = explainer.shap_values(test_sample)
                expected_value = explainer.expected_value

        # For other models, use KernelExplainer
        else:
            explainer = shap.KernelExplainer(
                model.predict_proba if hasattr(model, 'predict_proba') else model.predict,
                background_sample
            )
            shap_values = explainer.shap_values(test_sample)
            expected_value = explainer.expected_value

        # Handle multi-class output (shap_values can be a list for classification)
        if isinstance(shap_values, list):
            # For binary classification, take the positive class (index 1)
            if len(shap_values) == 2:
                shap_values = shap_values[1]
                # Handle expected_value for binary case
                if isinstance(expected_value, list):
                    expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0] if len(expected_value) > 0 else 0
                elif hasattr(expected_value, '__len__'):
                    # Handle numpy array or other sequence types
                    try:
                        expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0] if len(expected_value) > 0 else 0
                    except (TypeError, IndexError):
                        # If indexing fails, use as-is (will be handled later)
                        pass
                # If not a list/sequence, keep as-is
            else:
                # For multi-class, we'll use the first class or average
                shap_values = shap_values[0] if len(shap_values) > 0 else np.zeros_like(test_sample)
                # Handle expected_value for multi-case
                if isinstance(expected_value, list):
                    expected_value = expected_value[0] if len(expected_value) > 0 else 0
                elif hasattr(expected_value, '__len__'):
                    # Handle numpy array or other sequence types
                    try:
                        expected_value = expected_value[0] if len(expected_value) > 0 else 0
                    except (TypeError, IndexError):
                        expected_value = 0
                # If not a list/sequence, keep as-is

        # Ensure shap_values is 2D: (n_samples, n_features)
        if shap_values.ndim > 2:
            # If we have extra dimensions, take the mean or first appropriate slice
            if shap_values.shape[2] == 2:  # Binary case
                shap_values = shap_values[:, :, 1]  # Take positive class
            elif shap_values.shape[2] == 1:  # Single class
                shap_values = shap_values[:, :, 0]
            else:
                # Average across extra dimensions
                shap_values = np.mean(shap_values, axis=tuple(range(2, shap_values.ndim)))

        # Ensure we have the right shape
        if shap_values.ndim == 1:
            shap_values = shap_values.reshape(-1, 1)
        elif shap_values.ndim > 2:
            # Flatten extra dimensions beyond the first two
            original_shape = shap_values.shape
            if len(original_shape) > 2:
                # Reshape to (samples, features * other_dims) then try to recover
                new_shape = (original_shape[0], np.prod(original_shape[1:]))
                shap_values = shap_values.reshape(new_shape)
                # If we have too many features, truncate or average
                if new_shape[1] > len(feature_names_for_shap):
                    # Try to reshape back to expected feature count
                    if new_shape[1] % len(feature_names_for_shap) == 0:
                        # Reshape and average over the extra dimension
                        reshaped = shap_values.reshape(-1, len(feature_names_for_shap), new_shape[1] // len(feature_names_for_shap))
                        shap_values = np.mean(reshaped, axis=2)
                    else:
                        # Just take the first features we need
                        shap_values = shap_values[:, :len(feature_names_for_shap)]
                elif new_shape[1] < len(feature_names_for_shap):
                    # Pad with zeros if we have fewer features
                    padded = np.zeros((new_shape[0], len(feature_names_for_shap)))
                    padded[:, :new_shape[1]] = shap_values
                    shap_values = padded

        # Final shape check
        if len(shap_values.shape) != 2:
            # Force reshape to 2D
            shap_values = shap_values.reshape(len(test_sample), -1)
            # Truncate or pad to match feature count
            if shap_values.shape[1] > len(feature_names_for_shap):
                shap_values = shap_values[:, :len(feature_names_for_shap)]
            elif shap_values.shape[1] < len(feature_names_for_shap):
                padded = np.zeros((shap_values.shape[0], len(feature_names_for_shap)))
                padded[:, :shap_values.shape[1]] = shap_values
                shap_values = padded

        # Handle expected_value conversion to scalar float
        try:
            # If it's a numpy array, extract the scalar value
            if hasattr(expected_value, 'shape') and hasattr(expected_value, 'item'):
                if expected_value.size == 1:
                    expected_value = expected_value.item()
                else:
                    # If it's an array with multiple elements, take the first one
                    # or mean depending on context - for binary classification,
                    # we usually want the positive class which should be handled above
                    expected_value = float(expected_value.flat[0]) if hasattr(expected_value, 'flat') else float(expected_value[0])
            elif isinstance(expected_value, (list, tuple)) and len(expected_value) == 1:
                expected_value = expected_value[0]

            # Convert to float
            expected_value_float = float(expected_value) if not isinstance(expected_value, str) else 0.0
        except (ValueError, TypeError, AttributeError) as e:
            print(f"Warning: Could not convert expected_value to float: {expected_value}, error: {e}")
            expected_value_float = 0.0

        return {
            "shap_values": shap_values,
            "expected_value": expected_value_float,
            "feature_names": feature_names_for_shap
        }

    except Exception as e:
        print(f"Error computing SHAP values for {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def create_shap_summary_plot(shap_dict: dict, X: pd.DataFrame, model_name: str,
                            modality: str, split_name: str, output_dir: str):
    """
    Create and save SHAP summary plot.

    Args:
        shap_dict: Dictionary containing SHAP values and expected value
        X: Feature matrix
        model_name: Name of the model
        modality: Modality name
        split_name: Train-test split name
        output_dir: Directory to save the plot
    """
    if "error" in shap_dict:
        print(f"Skipping SHAP plot for {model_name} due to error: {shap_dict['error']}")
        return

    try:
        plt.figure(figsize=(10, 8))

        # Prepare data for plotting
        shap_values = shap_dict["shap_values"]
        feature_names = shap_dict["feature_names"]

        # Create a DataFrame for proper feature names
        if len(feature_names) == X.shape[1]:
            X_for_plot = X.iloc[:len(shap_values)] if len(X) > len(shap_values) else X
        else:
            # Use the feature names from shap_dict
            X_for_plot = pd.DataFrame(
                shap_values,
                columns=feature_names[:min(len(feature_names), shap_values.shape[1])]
            )
            # Truncate or pad shap_values to match
            if shap_values.shape[1] > len(feature_names):
                shap_values = shap_values[:, :len(feature_names)]
            elif shap_values.shape[1] < len(feature_names):
                # Pad with zeros if needed
                padding = np.zeros((shap_values.shape[0], len(feature_names) - shap_values.shape[1]))
                shap_values = np.hstack([shap_values, padding])

        # Create summary plot
        shap.summary_plot(
            shap_values,
            X_for_plot,
            feature_names=feature_names,
            show=False,
            plot_size=(10, 8)
        )

        plt.title(f'SHAP Summary Plot: {model_name} - {modality} ({split_name})', fontsize=14, pad=20)
        plt.tight_layout()

        # Save plot
        plot_filename = f"shap_summary_{model_name.lower().replace(' ', '_')}_{modality}_{split_name}.png"
        plot_path = os.path.join(output_dir, plot_filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"SHAP summary plot saved: {plot_path}")

    except Exception as e:
        print(f"Error creating SHAP summary plot for {model_name}: {e}")
        import traceback
        traceback.print_exc()


def explain_models_for_modality_split(modality: str, split_name: str, X: pd.DataFrame,
                                     y: pd.Series, output_dir: str):
    """
    Explain all models for a given modality and split.

    Args:
        modality: One of 'clinical', 'laboratory', or 'lifestyle'
        split_name: Train-test split identifier
        X: Feature matrix
        y: Target vector
        output_dir: Directory to save explanations
    """
    print(f"\n  Explaining models for {modality} ({split_name})...")

    # Create modality-specific output directory
    modality_dir = os.path.join(output_dir, modality)
    os.makedirs(modality_dir, exist_ok=True)

    # Limit samples for explanation to avoid excessive computation
    max_explain_samples = min(200, len(X))
    if len(X) > max_explain_samples:
        # Use a representative sample for explanation
        indices = np.random.RandomState(42).choice(len(X), max_explain_samples, replace=False)
        X_explain = X.iloc[indices]
        y_explain = y.iloc[indices]
        print(f"    Using {len(X_explain)} samples for SHAP explanation (out of {len(X)} total)")
    else:
        X_explain = X
        y_explain = y

    # Load models to explain
    model_info = []

    # Baseline models
    baseline_models = ['LogisticRegression', 'DecisionTree', 'RandomForest']
    for model_name in baseline_models:
        model_path = os.path.join(config.MODELS_DIR, modality, f"{model_name}_{split_name}.joblib")
        model = load_model(model_path)
        if model is not None:
            model_info.append(('baseline', model_name, model, False, None))

    # XGBoost model
    xgb_path = os.path.join(config.MODELS_DIR, 'xgboost', modality, f"xgboost_{split_name}.joblib")
    xgb_model = load_model(xgb_path)
    if xgb_model is not None:
        model_info.append(('xgboost', 'XGBoost', xgb_model, False, None))

    # Fusion model (requires base models)
    base_models = load_base_models_for_modality_split(modality, split_name)
    if base_models:
        fusion_path = os.path.join(config.MODELS_DIR, 'fusion', modality, f"fusion_{split_name}.joblib")
        fusion_model = load_model(fusion_path)
        if fusion_model is not None:
            model_info.append(('fusion', 'Fusion', fusion_model, True, base_models))

    # Explain each model
    for model_type, model_name, model, is_fusion, base_models in model_info:
        print(f"    Explaining {model_type} {model_name}...")

        # Get SHAP values (using a subset of data for efficiency)
        shap_dict = explain_model_with_shap(
            model, X_explain, model_name,
            list(X.columns),
            is_fusion=is_fusion,
            base_models=base_models
        )

        # Create SHAP summary plot
        create_shap_summary_plot(
            shap_dict, X_explain, model_name,
            modality, split_name, modality_dir
        )

        # Save SHAP values to file (optional)
        if "error" not in shap_dict:
            shap_file = os.path.join(
                modality_dir,
                f"shap_values_{model_name.lower().replace(' ', '_')}_{split_name}.npz"
            )
            try:
                np.savez(
                    shap_file,
                    shap_values=shap_dict["shap_values"],
                    expected_value=shap_dict["expected_value"],
                    feature_names=np.array(shap_dict["feature_names"])
                )
            except Exception as e:
                print(f"    Warning: Could not save SHAP values for {model_name}: {e}")


def main():
    """Main SHAP explanation function."""
    print("=" * 60)
    print("TRIFUSION-XAI SHAP EXPLAINABILITY")
    print("=" * 60)

    if not SHAP_AVAILABLE:
        print("SHAP is required for this script but failed to install.")
        return

    # Create output directory for SHAP explanations
    shap_dir = os.path.join(config.RESULTS_DIR, 'shap_explanations')
    os.makedirs(shap_dir, exist_ok=True)

    # Define modalities and splits
    modalities = ['clinical', 'laboratory', 'lifestyle']
    splits = [0.5, 0.3, 0.25, 0.2, 0.1]  # test sizes
    split_names = ['50-50', '70-30', '75-25', '80-20', '90-10']

    # Process each modality
    for modality in modalities:
        print(f"\n{'='*20} Processing {modality.upper()} modality {'='*20}")

        # Load and prepare data
        try:
            X, y = load_and_prepare_data(modality)
        except Exception as e:
            print(f"Error loading {modality} data: {e}")
            continue

        # Process each split
        for i, (test_size, split_name) in enumerate(zip(splits, split_names)):
            print(f"\n  Processing split {split_name} (test size: {test_size})")

            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=config.RANDOM_SEED, stratify=y
            )

            # Explain models using test set
            explain_models_for_modality_split(
                modality, split_name, X_test, y_test, shap_dir
            )

    print(f"\n{'='*60}")
    print(f"SHAP EXPLANATION COMPLETE")
    print(f"Results saved to: {shap_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()