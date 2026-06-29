"""
Comprehensive model evaluation suite for TriFusion-XAI project.
Loads all trained models (baseline, XGBoost, fusion), evaluates performance across
different train-test splits, and generates comprehensive reports and visualizations.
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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional
import itertools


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
                # print(f"  Generated predictions from {model_name}")
            else:
                # For models without predict_proba, use binary predictions
                pred = model.predict(X).astype(float)
                predictions.append(pred)
                model_names.append(model_name)
                # print(f"  Generated predictions from {model_name} (using predict)")
        except Exception as e:
            print(f"Warning: Could not generate predictions from {model_name}: {e}")

    if not predictions:
        raise ValueError("No valid predictions generated from base models")

    # Stack predictions as columns
    stacked_predictions = np.column_stack(predictions)
    # print(f"  Stacked predictions shape: {stacked_predictions.shape} (models: {model_names})")

    return stacked_predictions


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, is_fusion: bool = False, base_models: dict = None) -> dict:
    """
    Evaluate a model's performance.

    Args:
        model: Trained model
        X: Feature matrix
        y: Target values
        is_fusion: Whether this is a fusion model (requires special handling)
        base_models: Dictionary of base models needed for fusion model evaluation

    Returns:
        Dictionary of evaluation metrics
    """
    if model is None:
        return {
            'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
        }

    # Convert target to binary
    def convert_to_binary(y_series):
        y_numeric = pd.to_numeric(y_series, errors='coerce')
        return (y_numeric == 1.0).astype(int)

    y_binary = convert_to_binary(y)

    # Make predictions
    try:
        if is_fusion and base_models is not None:
            # For fusion models, we need to generate predictions from base models first
            X_meta = generate_base_model_predictions(base_models, X)
            y_pred = model.predict(X_meta)
            y_pred_proba = model.predict_proba(X_meta)[:, 1] if hasattr(model, 'predict_proba') else None
        else:
            # For regular models
            y_pred = model.predict(X)
            y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
    except Exception as e:
        print(f"Error making predictions: {e}")
        return {
            'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
        }

    # Calculate metrics
    try:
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
    except Exception as e:
        print(f"Error calculating metrics: {e}")
        metrics = {
            'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
        }

    return metrics


def load_base_models_for_modality_split(modality: str, split_name: str) -> dict:
    """
    Load base models needed for fusion model evaluation.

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
                # print(f"Loaded {model_name} for {modality} {split_name}")

    # Try to load from XGBoost models if available
    xgboost_dir = os.path.join(model_dir, 'xgboost', modality)
    if os.path.exists(xgboost_dir):
        xgb_filename = f'xgboost_{split_name}.joblib'
        xgb_path = os.path.join(xgboost_dir, xgb_filename)
        xgb_model = load_model(xgb_path)
        if xgb_model is not None:
            models['XGBoost'] = xgb_model
            # print(f"Loaded XGBoost for {modality} {split_name}")

    return models


def evaluate_all_models():
    """
    Evaluate all trained models across all modalities and splits.
    """
    print("=" * 60)
    print("TRIFUSION-XAI COMPREHENSIVE MODEL EVALUATION")
    print("=" * 60)

    # Create directories for evaluation results
    eval_dir = os.path.join(config.RESULTS_DIR, 'evaluation')
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(os.path.join(eval_dir, 'plots'), exist_ok=True)

    # Define modalities and splits
    modalities = ['clinical', 'laboratory', 'lifestyle']
    splits = [0.5, 0.3, 0.25, 0.2, 0.1]  # test sizes
    split_names = ['50-50', '70-30', '75-25', '80-20', '90-10']

    # Model types to evaluate
    model_types = {
        'baseline': ['LogisticRegression', 'DecisionTree', 'RandomForest'],
        'xgboost': ['XGBoost'],
        'fusion': ['Fusion']  # Our fusion model
    }

    # Store all evaluation results
    all_results = {
        'baseline': {},
        'xgboost': {},
        'fusion': {}
    }

    # Evaluate each modality
    for modality in modalities:
        print(f"\n{'='*20} Evaluating {modality.upper()} modality {'='*20}")

        # Load and prepare data
        try:
            X, y = load_and_prepare_data(modality)
        except Exception as e:
            print(f"Error loading {modality} data: {e}")
            continue

        # Evaluate each split
        for i, (test_size, split_name) in enumerate(zip(splits, split_names)):
            print(f"\n  Processing split {split_name} (test size: {test_size})")

            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=config.RANDOM_SEED, stratify=y
            )

            # Evaluate baseline models
            print("    Evaluating baseline models...")
            baseline_results = {}
            for model_name in model_types['baseline']:
                model_path = os.path.join(config.MODELS_DIR, modality, f"{model_name}_{split_name}.joblib")
                model = load_model(model_path)
                if model is not None:
                    metrics = evaluate_model(model, X_test, y_test)
                    baseline_results[model_name] = metrics
                    print(f"      {model_name}: Acc={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}, AUC={metrics['roc_auc']:.3f}")
                else:
                    baseline_results[model_name] = {
                        'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                    }
                    print(f"      {model_name}: Model not found or failed to load")

            # Evaluate XGBoost models
            print("    Evaluating XGBoost models...")
            xgboost_results = {}
            model_path = os.path.join(config.MODELS_DIR, 'xgboost', modality, f"xgboost_{split_name}.joblib")
            model = load_model(model_path)
            if model is not None:
                metrics = evaluate_model(model, X_test, y_test)
                xgboost_results['XGBoost'] = metrics
                print(f"      XGBoost: Acc={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}, AUC={metrics['roc_auc']:.3f}")
            else:
                xgboost_results['XGBoost'] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }
                print(f"      XGBoost: Model not found or failed to load")

            # Evaluate fusion models
            print("    Evaluating fusion models...")
            fusion_results = {}
            # Load base models needed for fusion
            base_models = load_base_models_for_modality_split(modality, split_name)
            if base_models:
                model_path = os.path.join(config.MODELS_DIR, 'fusion', modality, f"fusion_{split_name}.joblib")
                model = load_model(model_path)
                if model is not None:
                    metrics = evaluate_model(model, X_test, y_test, is_fusion=True, base_models=base_models)
                    fusion_results['Fusion'] = metrics
                    print(f"      Fusion: Acc={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}, AUC={metrics['roc_auc']:.3f}")
                else:
                    fusion_results['Fusion'] = {
                        'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                    }
                    print(f"      Fusion: Model not found or failed to load")
            else:
                fusion_results['Fusion'] = {
                    'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'roc_auc': 0.0
                }
                print(f"      Fusion: No base models available")

            # Store results
            if modality not in all_results['baseline']:
                all_results['baseline'][modality] = {}
                all_results['xgboost'][modality] = {}
                all_results['fusion'][modality] = {}

            all_results['baseline'][modality][split_name] = baseline_results
            all_results['xgboost'][modality][split_name] = xgboost_results
            all_results['fusion'][modality][split_name] = fusion_results

    # Save evaluation results
    results_file = os.path.join(eval_dir, 'comprehensive_evaluation_results.json')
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
    print(f"EVALUATION COMPLETE")
    print(f"Results saved to: {results_file}")
    print(f"{'='*60}")

    # Generate summary and visualizations
    generate_summary_report(all_results, eval_dir)
    create_comparison_plots(all_results, eval_dir)

    return all_results


def generate_summary_report(results: dict, eval_dir: str):
    """
    Generate a summary report of the evaluation results.

    Args:
        results: Evaluation results dictionary
        eval_dir: Directory to save the report
    """
    report_file = os.path.join(eval_dir, 'evaluation_summary.txt')

    with open(report_file, 'w') as f:
        f.write("TRIFUSION-XAI MODEL EVALUATION SUMMARY\n")
        f.write("=" * 50 + "\n\n")

        modalities = ['clinical', 'laboratory', 'lifestyle']
        splits = ['50-50', '70-30', '75-25', '80-20', '90-10']

        for modality in modalities:
            f.write(f"{modality.upper()} MODALITY:\n")
            f.write("-" * 30 + "\n")

            # Find best performing model across all splits and types
            best_f1 = 0
            best_model_type = ""
            best_model_name = ""
            best_split = ""

            for model_type in ['baseline', 'xgboost', 'fusion']:
                if modality not in results[model_type]:
                    continue
                for split_name in splits:
                    if split_name not in results[model_type][modality]:
                        continue
                    for model_name, metrics in results[model_type][modality][split_name].items():
                        if metrics['f1'] > best_f1:
                            best_f1 = metrics['f1']
                            best_model_type = model_type
                            best_model_name = model_name
                            best_split = split_name

            f.write(f"Best Overall Model: {best_model_type} {best_model_name} ({best_split})\n")
            f.write(f"  F1 Score: {best_f1:.4f}\n\n")

            # Show performance by model type
            for model_type in ['baseline', 'xgboost', 'fusion']:
                if modality not in results[model_type]:
                    continue
                f.write(f"  {model_type.upper()} MODELS:\n")
                for split_name in splits:
                    if split_name not in results[model_type][modality]:
                        continue
                    for model_name, metrics in results[model_type][modality][split_name].items():
                        f.write(f"    {model_name} ({split_name}): ")
                        f.write(f"Acc={metrics['accuracy']:.3f}, ")
                        f.write(f"F1={metrics['f1']:.3f}, ")
                        f.write(f"AUC={metrics['roc_auc']:.3f}\n")
                f.write("\n")

    print(f"Summary report saved to: {report_file}")


def create_comparison_plots(results: dict, eval_dir: str):
    """
    Create comparison plots for model performance.

    Args:
        results: Evaluation results dictionary
        eval_dir: Directory to save the plots
    """
    try:
        plt.style.use('seaborn-v0_8')
        modalities = ['clinical', 'laboratory', 'lifestyle']
        splits = ['50-50', '70-30', '75-25', '80-20', '90-10']

        # Create a figure for F1 scores comparison
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Model F1 Score Comparison by Modality and Split', fontsize=16)

        for idx, modality in enumerate(modalities):
            ax = axes[idx]

            # Prepare data for plotting
            model_types = ['baseline', 'xgboost', 'fusion']
            model_labels = {
                'baseline': ['LogisticRegression', 'DecisionTree', 'RandomForest'],
                'xgboost': ['XGBoost'],
                'fusion': ['Fusion']
            }

            x = np.arange(len(splits))  # the label locations
            width = 0.25  # width of the bars
            multiplier = 0

            for model_type in model_types:
                if modality not in results[model_type]:
                    continue
                offset = width * multiplier
                for model_name in model_labels[model_type]:
                    f1_scores = []
                    for split_name in splits:
                        if (split_name in results[model_type][modality] and
                            model_name in results[model_type][modality][split_name]):
                            f1_scores.append(results[model_type][modality][split_name][model_name]['f1'])
                        else:
                            f1_scores.append(0)
                    offset += width
                    ax.bar(x + offset - width, f1_scores, width, label=f'{model_type.capitalize()} {model_name}')

            ax.set_xlabel('Train-Test Split')
            ax.set_ylabel('F1 Score')
            ax.set_title(f'{modality.capitalize()} Modality')
            ax.set_xticks(x + width)
            ax.set_xticklabels(splits)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_file = os.path.join(eval_dir, 'plots', 'f1_comparison.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"F1 comparison plot saved to: {plot_file}")

        # Create a figure for AUC scores comparison
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Model AUC Score Comparison by Modality and Split', fontsize=16)

        for idx, modality in enumerate(modalities):
            ax = axes[idx]

            # Prepare data for plotting
            model_types = ['baseline', 'xgboost', 'fusion']
            model_labels = {
                'baseline': ['LogisticRegression', 'DecisionTree', 'RandomForest'],
                'xgboost': ['XGBoost'],
                'fusion': ['Fusion']
            }

            x = np.arange(len(splits))  # the label locations
            width = 0.25  # width of the bars
            multiplier = 0

            for model_type in model_types:
                if modality not in results[model_type]:
                    continue
                offset = width * multiplier
                for model_name in model_labels[model_type]:
                    auc_scores = []
                    for split_name in splits:
                        if (split_name in results[model_type][modality] and
                            model_name in results[model_type][modality][split_name]):
                            auc_scores.append(results[model_type][modality][split_name][model_name]['roc_auc'])
                        else:
                            auc_scores.append(0)
                    offset += width
                    ax.bar(x + offset - width, auc_scores, width, label=f'{model_type.capitalize()} {model_name}')

            ax.set_xlabel('Train-Test Split')
            ax.set_ylabel('AUC Score')
            ax.set_title(f'{modality.capitalize()} Modality')
            ax.set_xticks(x + width)
            ax.set_xticklabels(splits)
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_file = os.path.join(eval_dir, 'plots', 'auc_comparison.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"AUC comparison plot saved to: {plot_file}")

    except Exception as e:
        print(f"Error creating plots: {e}")
        print("Plotting requires matplotlib. Install with: pip install matplotlib seaborn")


def main():
    """Main evaluation function."""
    results = evaluate_all_models()
    return results


if __name__ == "__main__":
    main()