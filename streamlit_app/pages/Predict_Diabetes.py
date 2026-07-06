"""
==========================================================
TriFusion-XAI
Predict Diabetes
Part 1 - Foundation
==========================================================
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------------------------------
# Backend
# ---------------------------------------------------------

from utils.predictor import (
    predict_diabetes
)

from utils.helpers import (
    probability_to_percent,
    risk_level
)

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Diabetes Screening",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------------------------
# CSS
# ---------------------------------------------------------
#----------------------------------------------------------
# Prediction Page Background
# -------------------------------------------------------
css_path = (
    Path(__file__).parents[1]
    / "assets"
    / "style.css"
)



if css_path.exists():
    with open(css_path) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


@st.cache_data
def load_v2_shap_importance():
    shap_dir = (
        Path(__file__).resolve().parents[2]
        / "results"
        / "deployment_v2"
        / "shap"
    )
    data = {}
    for modality in ["clinical", "laboratory", "lifestyle"]:
        path = shap_dir / f"{modality}_feature_importance.csv"
        if path.exists():
            df = pd.read_csv(path)
            data[modality] = df.rename(
                columns={
                    "feature": "Feature",
                    "mean_abs_shap": "Mean |SHAP|"
                }
            )
        else:
            data[modality] = pd.DataFrame()
    return data

# ---------------------------------------------------------
# Session State
# ---------------------------------------------------------

defaults = {
    "prediction_complete": False,
    "prediction_results": None,
    "current_step": 1
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:

    st.markdown("## 🩺 TriFusion-XAI")

    st.caption(
        "Clinical screening decision-support prototype"
    )

    st.divider()

    st.success("Clinical model")

    st.success("Laboratory model")

    st.success("Lifestyle model")

    st.success("Fusion model")

    st.success("Explainability")

    st.divider()

    st.markdown(
        """
### Screening Workflow

Clinical

⬇

Laboratory

⬇

Lifestyle

⬇

Late Fusion

⬇

Risk Assessment
"""
    )

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown(
"""
<div class="hero">

<h1>Clinical Diabetes Risk Screening</h1>

<h3>

Decision-support estimate using clinical, laboratory, and lifestyle information

</h3>

<p>

TriFusion-XAI estimates Type 2 Diabetes risk for research and educational screening support.
This result is not a medical diagnosis and should be confirmed by a licensed clinician.

</p>

</div>

""",
unsafe_allow_html=True
)

# ---------------------------------------------------------
# Progress
# ---------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.success("① Clinical")

with c2:
    st.info("② Laboratory")

with c3:
    st.info("③ Lifestyle")

with c4:
    st.info("④ Assessment")

st.write("")

progress = st.progress(25)

st.caption("Step 1 of 4")

st.divider()

# ---------------------------------------------------------
# Helper Dictionaries
# ---------------------------------------------------------

gender_map = {
    "Male": 1,
    "Female": 2
}

yes_no = {
    "Yes": 1,
    "No": 2
}

diet_map = {
    "Excellent": 1,
    "Very good": 2,
    "Good": 3,
    "Fair": 4,
    "Poor": 5
}

alcohol_frequency_map = {
    "Never in the last year": 0,
    "Every day": 1,
    "Nearly every day": 2,
    "3 to 4 times a week": 3,
    "2 times a week": 4,
    "Once a week": 5,
    "2 to 3 times a month": 6,
    "Once a month": 7,
    "7 to 11 times in the last year": 8,
    "3 to 6 times in the last year": 9,
    "1 to 2 times in the last year": 10
}

milk_frequency_map = {
    "Never": 0,
    "Rarely - less than once a week": 1,
    "Sometimes - once a week or more, but less than once a day": 2,
    "Often - once a day or more": 3,
    "Varied": 4
}

# ---------------------------------------------------------
# Clinical Information
# ---------------------------------------------------------

st.markdown("## 🏥 Patient Information")

left, right = st.columns(2)

with left:

    age = st.number_input(
        "Age (Years)",
        18,
        100,
        35
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    height = st.number_input(
        "Height (cm)",
        120.0,
        230.0,
        170.0
    )

    weight = st.number_input(
        "Weight (kg)",
        30.0,
        250.0,
        70.0
    )

with right:

    bmi = weight / ((height / 100) ** 2)

    st.metric(
        "Calculated BMI",
        f"{bmi:.2f}"
    )

    waist = st.number_input(
        "Waist Circumference (cm)",
        40.0,
        180.0,
        85.0
    )

    systolic = st.number_input(
        "Systolic Blood Pressure",
        70,
        240,
        120
    )

    diastolic = st.number_input(
        "Diastolic Blood Pressure",
        40,
        150,
        80
    )

# ---------------------------------------------------------
# BMI Status
# ---------------------------------------------------------

if bmi < 18.5:

    st.info("BMI Status : Underweight")

elif bmi < 25:

    st.success("BMI Status : Normal")

elif bmi < 30:

    st.warning("BMI Status : Overweight")

else:

    st.error("BMI Status : Obese")

# ---------------------------------------------------------
# Blood Pressure Status
# ---------------------------------------------------------

if systolic < 120 and diastolic < 80:

    st.success("Blood Pressure : Normal")

elif systolic < 130:

    st.warning("Blood Pressure : Elevated")

elif systolic < 140:

    st.warning("Blood Pressure : Hypertension Stage 1")

else:

    st.error("Blood Pressure : Hypertension Stage 2")

st.divider()

# ==========================================================
# Laboratory Information
# ==========================================================

st.markdown("## 🧪 Laboratory Investigation")

lab1, lab2 = st.columns(2)

with lab1:

    hba1c = st.number_input(
        "HbA1c (%)",
        min_value=3.0,
        max_value=18.0,
        value=5.6,
        step=0.1
    )

    glucose = st.number_input(
        "Fasting Glucose (mg/dL)",
        min_value=40.0,
        max_value=400.0,
        value=95.0
    )

    cholesterol = st.number_input(
        "Total Cholesterol (mg/dL)",
        min_value=50.0,
        max_value=500.0,
        value=180.0
    )

with lab2:

    hdl = st.number_input(
        "HDL Cholesterol (mg/dL)",
        min_value=10.0,
        max_value=120.0,
        value=50.0
    )

    triglycerides = st.number_input(
        "Triglycerides (mg/dL)",
        min_value=20.0,
        max_value=1000.0,
        value=150.0
    )

    ldl = st.number_input(
        "LDL Cholesterol (mg/dL)",
        min_value=20.0,
        max_value=350.0,
        value=100.0
    )

st.info(
"""
Reference Values

• HbA1c < 5.7 %

• Glucose < 100 mg/dL

• Total Cholesterol < 200 mg/dL

• HDL > 40 mg/dL

• LDL < 100 mg/dL

• Triglycerides < 150 mg/dL
"""
)

st.divider()

# ==========================================================
# Lifestyle Information
# ==========================================================

st.markdown("## 🏃 Lifestyle Assessment")

life1, life2 = st.columns(2)

with life1:

    smoking = st.radio(
        "Smoked at least 100 cigarettes in life",
        ["No", "Yes"],
        horizontal=True
    )

    vigorous_work = st.radio(
        "Vigorous work activity for at least 10 minutes",
        ["No", "Yes"],
        horizontal=True
    )

    moderate_work = st.radio(
        "Moderate work activity for at least 10 minutes",
        ["Yes", "No"],
        horizontal=True
    )

    sleep_hours = st.slider(
        "Sleep Duration (hours)",
        2,
        12,
        7
    )

with life2:

    alcohol_frequency = st.selectbox(
        "Alcohol frequency in the past 12 months",
        list(alcohol_frequency_map.keys()),
        index=10
    )

    alcohol_drinks = st.number_input(
        "Average alcoholic drinks per drinking day",
        1,
        15,
        1
    )

    healthy_diet = st.selectbox(
        "Overall diet health",
        options=[
            "Excellent",
            "Very good",
            "Good",
            "Fair",
            "Poor"
        ],
        index=2
    )

    milk_frequency = st.selectbox(
        "Milk product consumption in the past 30 days",
        list(milk_frequency_map.keys()),
        index=2
    )

st.divider()

# ==========================================================
# Prepare Input Dictionary
# ==========================================================

user_inputs = {

    # Clinical

    "RIDAGEYR": age,

    "RIAGENDR": gender_map[gender],

    "BMXHT": height,

    "BMXWT": weight,

    "BMXBMI": bmi,

    "BMXWAIST": waist,

    "BPXOSY1": systolic,

    "BPXODI1": diastolic,

    # Laboratory

    "LBXGH": hba1c,

    "LBXGLU": glucose,

    "LBXTC": cholesterol,

    "LBDHDD": hdl,

    "LBXTR": triglycerides,

    "LBDLDL": ldl,

    # Lifestyle

    "SMQ020": yes_no[smoking],

    "PAQ605": yes_no[vigorous_work],

    "PAQ620": yes_no[moderate_work],

    "ALQ121": alcohol_frequency_map[alcohol_frequency],

    "ALQ130": None if alcohol_frequency_map[alcohol_frequency] == 0 else alcohol_drinks,

    "SLD012": sleep_hours,

    "DBQ700": diet_map[healthy_diet],

    "DBQ197": milk_frequency_map[milk_frequency]

}

# ==========================================================
# Prediction Section
# ==========================================================

st.markdown("## Clinical Risk Assessment")

predict = st.button(
    "Assess Diabetes Risk",
    width="stretch"
)

if predict:

    progress = st.progress(0)

    status = st.empty()

    status.info("Applying saved preprocessing and loading the clinical model...")

    progress.progress(20)

    status.info("Loading the laboratory model...")

    progress.progress(40)

    status.info("Loading the lifestyle model...")

    progress.progress(60)

    status.info("Combining model signals with late fusion...")

    progress.progress(80)

    results = predict_diabetes(
        user_inputs
    )

    progress.progress(100)

    status.success(
        "Assessment completed successfully"
    )

    st.session_state.prediction_results = results

    st.session_state.prediction_complete = True

st.divider()
# ==========================================================
# Results Dashboard
# ==========================================================

if st.session_state.prediction_complete:

    results = st.session_state.prediction_results

    clinical_prob = results["clinical_probability"]
    laboratory_prob = results["laboratory_probability"]
    lifestyle_prob = results["lifestyle_probability"]

    final_prob = results["final_probability"]
    prediction = results["prediction"]
    model_risk = results.get("model_risk_level", risk_level(final_prob).replace("🟢 ", "").replace("🟠 ", "").replace("🔴 ", ""))
    combined_risk = results.get("combined_risk_level", model_risk)
    guardrail = results.get("lab_guardrail", {"level": "Low", "reasons": []})

    st.markdown("---")

    st.markdown(
        """
# Screening Assessment
"""
    )

    # ----------------------------------------------------------
    # Probability Cards
    # ----------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Clinical Signal",
            f"{probability_to_percent(clinical_prob)} %"
        )

        st.progress(float(clinical_prob))

    with c2:

        st.metric(
            "Laboratory Signal",
            f"{probability_to_percent(laboratory_prob)} %"
        )

        st.progress(float(laboratory_prob))

    with c3:

        st.metric(
            "Lifestyle Signal",
            f"{probability_to_percent(lifestyle_prob)} %"
        )

        st.progress(float(lifestyle_prob))

    st.markdown("---")

    # ----------------------------------------------------------
    # Gauge Chart
    # ----------------------------------------------------------

    gauge = go.Figure(
        go.Indicator(

            mode="gauge+number",

            value=probability_to_percent(final_prob),

            number={"suffix":" %"},

                title={"text":"Model-Estimated Diabetes Probability"},

            gauge={

                "axis":{"range":[0,100]},

                "bar":{"color":"royalblue"},

                "steps":[

                    {

                        "range":[0,30],

                        "color":"#16a34a"

                    },

                    {

                        "range":[30,70],

                        "color":"#f59e0b"

                    },

                    {

                        "range":[70,100],

                        "color":"#dc2626"

                    }

                ]

            }

        )

    )

    gauge.update_layout(
        height=380,
        margin=dict(l=20,r=20,t=40,b=20)
    )

    left,right = st.columns([2,1])

    with left:

        st.plotly_chart(
            gauge,
            width="stretch"
        )

    with right:

        if combined_risk == "Low":

            st.success("Overall Screening Label: Low")

        elif combined_risk == "Moderate":

            st.warning("Overall Screening Label: Moderate")

        else:

            st.error("Overall Screening Label: High")

        st.metric(
            "Estimated Probability",
            f"{probability_to_percent(final_prob)} %"
        )

        st.metric(
            "Model Risk Label",
            model_risk
        )

        st.metric(
            "Screening Classification",
            "Diabetes likely" if prediction==1 else "Diabetes not indicated"
        )

    if guardrail.get("reasons"):

        st.warning(
            "Clinical lab threshold flag: "
            + " ".join(guardrail["reasons"])
            + " The overall screening label is elevated for safety; confirm with a licensed clinician."
        )

    st.markdown("---")

    # ----------------------------------------------------------
    # Recommendation
    # ----------------------------------------------------------

    st.subheader("Suggested Clinical Follow-up")

    if combined_risk == "Low":

        st.success(
            """
### Low Risk

- Continue routine preventive care.

- Maintain regular physical activity and a balanced diet.

- Repeat diabetes screening according to clinician guidance.
"""
        )

    elif combined_risk == "Moderate":

        st.warning(
            """
### Moderate Risk

- Schedule follow-up screening with a clinician.

- Review diet, activity, weight, and cardiometabolic risk factors.

- Consider repeat HbA1c or fasting glucose testing if clinically appropriate.

- Monitor glucose trends if advised by a healthcare professional.
"""
        )

    else:

        st.error(
            """
### High Risk

- Arrange prompt clinical review and confirmatory testing.

- Review HbA1c and fasting glucose with a licensed clinician.

- Discuss individualized lifestyle and treatment planning.

- Continue monitoring only under appropriate medical guidance.
"""
        )

    st.markdown("---")

    # ----------------------------------------------------------
    # Summary
    # ----------------------------------------------------------

    st.subheader("Assessment Summary")

    summary = pd.DataFrame({

        "Model":[

            "Clinical",

            "Laboratory",

            "Lifestyle",

            "Late Fusion"

        ],

        "Value":[

            f"{probability_to_percent(clinical_prob)} %",

            f"{probability_to_percent(laboratory_prob)} %",

            f"{probability_to_percent(lifestyle_prob)} %",

            f"{probability_to_percent(final_prob)} %"

        ]

    })

    summary.loc[len(summary)] = [
        "Display Risk Label",
        combined_risk
    ]

    st.dataframe(
        summary,
        width="stretch",
        hide_index=True
    )

    csv = summary.to_csv(index=False).encode("utf-8")

    st.download_button(

        "Download Assessment Summary",

        csv,

        "prediction_summary.csv",

        "text/csv"

    )

    st.markdown("---")

    # ----------------------------------------------------------
    # Explainability
    # ----------------------------------------------------------

    with st.expander("Model Explanation: SHAP Feature Importance", expanded=True):

        shap_data = load_v2_shap_importance()
        tab1, tab2, tab3 = st.tabs(["Clinical", "Laboratory", "Lifestyle"])

        with tab1:
            clinical_shap = shap_data["clinical"]
            if clinical_shap.empty:
                st.info("Clinical SHAP results are not available yet.")
            else:
                st.dataframe(
                    clinical_shap.head(8),
                    width="stretch",
                    hide_index=True
                )

        with tab2:
            laboratory_shap = shap_data["laboratory"]
            if laboratory_shap.empty:
                st.info("Laboratory SHAP results are not available yet.")
            else:
                st.dataframe(
                    laboratory_shap.head(6),
                    width="stretch",
                    hide_index=True
                )

        with tab3:
            lifestyle_shap = shap_data["lifestyle"]
            if lifestyle_shap.empty:
                st.info("Lifestyle SHAP results are not available yet.")
            else:
                st.dataframe(
                    lifestyle_shap.head(8),
                    width="stretch",
                    hide_index=True
                )

    with st.expander("🧪 Model-Ready Scaled Inputs"):

        processed_inputs = results.get("processed_inputs", {})

        st.caption(
            "These are the exact values sent to the v2 XGBoost models after saved training imputers and MinMax scalers are applied."
        )

        for modality in ["clinical", "laboratory", "lifestyle"]:
            if modality in processed_inputs:
                st.markdown(f"#### {modality.title()}")
                st.dataframe(
                    processed_inputs[modality],
                    width="stretch",
                    hide_index=True
                )
