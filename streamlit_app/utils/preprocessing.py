"""
Deployment-consistent preprocessing for Streamlit inference.

This module reuses the v2 preprocessing artifacts created during training:
numeric imputers, optional categorical imputers/encoders, and MinMax scalers.
Raw form values are never sent directly to the models.
"""

import pandas as pd

from utils.loader import load_preprocessing_artifacts, load_selected_features


def _as_dataframe(raw_input):
    if isinstance(raw_input, pd.DataFrame):
        return raw_input.copy()
    return pd.DataFrame([raw_input])


def _encode_with_training_classes(series, encoder):
    classes = list(encoder.classes_)
    fallback = classes[0]
    values = series.astype(str).where(series.astype(str).isin(classes), fallback)
    return encoder.transform(values)


def _prepare_modality(df, modality, feature_columns, artifacts):
    metadata = artifacts[modality]["metadata"]
    numeric_columns = metadata.get("numeric_columns", [])
    categorical_columns = metadata.get("categorical_columns", [])

    missing = [feature for feature in feature_columns if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing required {modality} input fields: {missing}")

    raw = df[feature_columns].copy()
    transformed = pd.DataFrame(index=raw.index)

    if numeric_columns:
        numeric = raw[numeric_columns].apply(pd.to_numeric, errors="coerce")
        transformed[numeric_columns] = artifacts[modality]["numeric_imputer"].transform(numeric)

    if categorical_columns:
        categorical = raw[categorical_columns].astype("object")
        categorical = pd.DataFrame(
            artifacts[modality]["categorical_imputer"].transform(categorical),
            columns=categorical_columns,
            index=raw.index,
        )
        encoders = artifacts[modality].get("label_encoders", {})
        for column in categorical_columns:
            transformed[column] = _encode_with_training_classes(categorical[column], encoders[column])

    transformed = transformed[feature_columns].astype(float)
    scaled = artifacts[modality]["scaler"].transform(transformed)
    return pd.DataFrame(scaled, columns=feature_columns, index=raw.index)


def prepare_input(raw_input):
    df = _as_dataframe(raw_input)
    selected_features = load_selected_features()
    artifacts = load_preprocessing_artifacts()

    return (
        _prepare_modality(df, "clinical", selected_features["clinical"], artifacts),
        _prepare_modality(df, "laboratory", selected_features["laboratory"], artifacts),
        _prepare_modality(df, "lifestyle", selected_features["lifestyle"], artifacts),
    )


def prepare_dataframe(df: pd.DataFrame):
    return prepare_input(df)
