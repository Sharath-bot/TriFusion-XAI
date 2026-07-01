"""
Compute preprocessing parameters for TriFusion-XAI model inference.
This script replicates the preprocessing steps used during training and saves
the necessary parameters (imputation values, encoding maps, scaling parameters)
to enable consistent transformation of user input at prediction time.
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

import config
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

def load_master_dataset():
    """Load the master dataset."""
    return pd.read_csv(config.MASTER_DATASET_PATH)

def separate_features_target(df, target_column='DIQ010'):
    """Separate features and target."""
    if target_column not in df.columns:
        # Try to find a diabetes indicator column
        diabetes_cols = [col for col in df.columns if 'DIQ' in col and '010' in col]
        if diabetes_cols:
            target_column = diabetes_cols[0]
        else:
            raise ValueError("Target column for diabetes not found.")
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y

def compute_preprocessing_params():
    print("Loading master dataset...")
    df = load_master_dataset()
    print(f"Dataset shape: {df.shape}")

    # Separate features and target
    X, y = separate_features_target(df)
    print(f"Features shape: {X.shape}, Target shape: {y.shape}")

    # Identify column types
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    print(f"Found {len(numeric_cols)} numeric columns and {len(categorical_cols)} categorical columns")

    # Containers for parameters
    num_impute_mean = {}          # numeric column -> mean used for imputation
    cat_fill_mode = {}            # categorical column -> mode used for filling missing
    label_encoders = {}           # categorical column -> LabelEncoder object
    processed_means = {}          # column -> mean after imputation/encoding (for scaling)
    processed_stds = {}           # column -> std after imputation/encoding (for scaling)
    dropped_columns = []          # columns that were dropped

    # Make a copy to avoid warnings
    X_processed = X.copy()

    # Step 1: Handle numeric columns - impute missing with mean
    print("Processing numeric columns...")
    for col in numeric_cols:
        if X_processed[col].isnull().all():
            print(f"  Warning: Column '{col}' has all NaN values - dropping")
            dropped_columns.append(col)
            continue
        # Compute mean ignoring NaNs
        col_mean = X_processed[col].mean()
        num_impute_mean[col] = col_mean
        # Fill missing
        X_processed[col] = X_processed[col].fillna(col_mean)

    # Step 2: Handle categorical columns - fill missing with mode
    print("Processing categorical columns...")
    for col in categorical_cols:
        if X_processed[col].isnull().all():
            fill_val = 'Unknown'  # placeholder when all missing
            print(f"  Warning: Column '{col}' has all NaN values - filling with '{fill_val}'")
        else:
            mode_val = X_processed[col].mode()
            if not mode_val.empty:
                fill_val = mode_val.iloc[0]
            else:
                fill_val = 'Unknown'
        cat_fill_mode[col] = fill_val
        # Fill missing
        X_processed[col] = X_processed[col].fillna(fill_val)

    # Step 3: Label encode categorical columns
    print("Label encoding categorical columns...")
    for col in categorical_cols:
        if col in dropped_columns:
            continue
        try:
            le = LabelEncoder()
            # Fit on string representation to handle mixed types
            encoded = le.fit_transform(X_processed[col].astype(str))
            label_encoders[col] = le
            X_processed[col] = encoded
        except Exception as e:
            print(f"  Warning: Could not encode column '{col}': {e}. Dropping column.")
            dropped_columns.append(col)
            # Remove from dicts if added
            if cat_fill_mode.get(col):
                del cat_fill_mode[col]

    # Remove dropped columns from X_processed
    if dropped_columns:
        X_processed = X_processed.drop(columns=dropped_columns)
        print(f"Dropped {len(dropped_columns)} columns: {dropped_columns}")

    # Step 4: Compute mean and std for scaling (after imputation and encoding)
    print("Computing scaling parameters...")
    # At this point, all columns should be numeric
    # Compute mean and std
    col_means = X_processed.mean()
    col_stds = X_processed.std()

    # Replace zero std with 1 to avoid division by zero
    col_stds = col_stds.replace(0, 1)

    for col in X_processed.columns:
        processed_means[col] = float(col_means[col])
        processed_stds[col] = float(col_stds[col])

    # Prepare final parameters dict
    params = {
        'numeric_cols': numeric_cols,
        'categorical_cols': categorical_cols,
        'num_impute_mean': num_impute_mean,
        'cat_fill_mode': cat_fill_mode,
        'label_encoders': label_encoders,
        'processed_means': processed_means,
        'processed_stds': processed_stds,
        'dropped_columns': dropped_columns,
        'feature_order': list(X_processed.columns)  # order after processing
    }

    # Save to file
    output_path = os.path.join(project_root, 'preprocessing_params.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(params, f)
    print(f"Preprocessing parameters saved to {output_path}")
    print(f"Number of features after processing: {len(params['feature_order'])}")

    # Also save a lightweight version for quick loading (optional)
    # Could also save as well be same file.

    return params

if __name__ == "__main__":
    compute_preprocessing_params()