# ==========================================================
# TriFusion-XAI v2
# Deployment-consistent prediction pipeline
# ==========================================================

import pandas as pd

from utils.loader import load_models
from utils.preprocessing import prepare_input


RISK_ORDER = {
    "Low": 0,
    "Moderate": 1,
    "High": 2,
}


def probability_risk_level(probability):
    if probability < 0.30:
        return "Low"
    if probability < 0.70:
        return "Moderate"
    return "High"


def lab_guardrail(user_inputs):
    """Apply ADA-style lab threshold flags alongside the ML prediction."""
    a1c = user_inputs.get("LBXGH")
    glucose = user_inputs.get("LBXGLU")
    reasons = []
    level = "Low"

    if a1c is not None:
        if a1c >= 6.5:
            level = "High"
            reasons.append("HbA1c is in the diabetes range (>= 6.5%).")
        elif a1c >= 5.7 and RISK_ORDER[level] < RISK_ORDER["Moderate"]:
            level = "Moderate"
            reasons.append("HbA1c is in the prediabetes range (5.7% to 6.4%).")

    if glucose is not None:
        if glucose >= 126:
            level = "High"
            reasons.append("Fasting glucose is in the diabetes range (>= 126 mg/dL).")
        elif glucose >= 100 and RISK_ORDER[level] < RISK_ORDER["Moderate"]:
            level = "Moderate"
            reasons.append("Fasting glucose is in the prediabetes range (100 to 125 mg/dL).")

    return {
        "level": level,
        "reasons": reasons,
    }


def combined_risk_level(model_probability, guardrail):
    model_level = probability_risk_level(model_probability)
    guardrail_level = guardrail["level"]
    if RISK_ORDER[guardrail_level] > RISK_ORDER[model_level]:
        return guardrail_level
    return model_level


def predict_modalities(clinical_df, laboratory_df, lifestyle_df, models):
    clinical_prob = models["clinical"].predict_proba(clinical_df)[0][1]
    laboratory_prob = models["laboratory"].predict_proba(laboratory_df)[0][1]
    lifestyle_prob = models["lifestyle"].predict_proba(lifestyle_df)[0][1]
    return clinical_prob, laboratory_prob, lifestyle_prob


def fusion_prediction(clinical_prob, laboratory_prob, lifestyle_prob, models):
    fusion_df = pd.DataFrame(
        [
            {
                "clinical_probability": clinical_prob,
                "laboratory_probability": laboratory_prob,
                "lifestyle_probability": lifestyle_prob,
            }
        ]
    )

    final_probability = models["fusion"].predict_proba(fusion_df)[0][1]
    final_prediction = models["fusion"].predict(fusion_df)[0]
    return int(final_prediction), float(final_probability)


def predict_diabetes(user_inputs):
    models = load_models()
    clinical_df, laboratory_df, lifestyle_df = prepare_input(user_inputs)

    clinical_prob, laboratory_prob, lifestyle_prob = predict_modalities(
        clinical_df,
        laboratory_df,
        lifestyle_df,
        models,
    )

    final_prediction, final_probability = fusion_prediction(
        clinical_prob,
        laboratory_prob,
        lifestyle_prob,
        models,
    )
    guardrail = lab_guardrail(user_inputs)
    combined_level = combined_risk_level(final_probability, guardrail)

    return {
        "clinical_probability": float(clinical_prob),
        "laboratory_probability": float(laboratory_prob),
        "lifestyle_probability": float(lifestyle_prob),
        "final_probability": final_probability,
        "prediction": final_prediction,
        "model_risk_level": probability_risk_level(final_probability),
        "combined_risk_level": combined_level,
        "lab_guardrail": guardrail,
        "processed_inputs": {
            "clinical": clinical_df,
            "laboratory": laboratory_df,
            "lifestyle": lifestyle_df,
        },
    }
