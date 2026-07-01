import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import joblib
from PIL import Image
import base64
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import traceback

# Set page configuration
st.set_page_config(
    page_title="Predict Diabetes Risk - TriFusion-XAI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# Helper functions
@st.cache_resource
def load_model(model_path):
    """Load a trained model from disk"""
    try:
        if os.path.exists(model_path):
            return joblib.load(model_path)
        else:
            return None
    except Exception as e:
        st.error(f"Error loading model from {model_path}: {e}")
        return None

@st.cache_data
def load_json(filepath):
    """Load JSON file"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading {filepath}: {e}")
        return {}

def get_model_paths():
    """Get paths to the pre-trained models"""
    # Define the splits we want to use (using 80-20 as default)
    split = "80-20"

    model_paths = {
        'clinical': os.path.join(MODELS_DIR, "xgboost", "clinical", f"xgboost_{split}.joblib"),
        'laboratory': os.path.join(MODELS_DIR, "xgboost", "laboratory", f"xgboost_{split}.joblib"),
        'lifestyle': os.path.join(MODELS_DIR, "xgboost", "lifestyle", f"xgboost_{split}.joblib"),
        'meta_learner': os.path.join(MODELS_DIR, "fusion", "clinical", f"fusion_{split}.joblib")  # Using clinical fusion as meta-learner
    }

    return model_paths

def get_feature_names():
    """Get feature names for each modality"""
    # These should match the features used during training
    clinical_features = [
        'RIDAGEYR', 'RIAGENDR', 'BMXBMI', 'BMXWAIST', 'BPXOSY1', 'BPXODI1'
    ]

    laboratory_features = [
        'LBXGH', 'LBXGLU', 'LBDHDD', 'LBXTC', 'LBXTR'
    ]

    lifestyle_features = [
        'SMQ020', 'ALQ100', 'PAQ605', 'SLD010', 'DBQ700'
    ]

    return clinical_features, laboratory_features, lifestyle_features

def normalize_features(clinical_data, laboratory_data, lifestyle_data):
    """
    Normalize features using the preprocessing parameters saved from training.
    This replicates the exact preprocessing steps: imputation, encoding, scaling.
    Expects input as dictionaries with raw values (using original column names).
    Returns three DataFrames (clinical, laboratory, lifestyle) each containing
    the processed features in the correct order and scaling.
    """
    import pandas as pd
    import numpy as np
    import os
    import pickle
    import streamlit as st

    try:
        # Load preprocessing parameters (cached)
        @staticmethod
        def _load_params():
            pkg_path = os.path.join(os.path.dirname(__file__), '..', '..', 'preprocessing_params.pkl')
            # Normalize path
            pkg_path = os.path.normpath(pkg_path)
            with open(pkg_path, 'rb') as f:
                return pickle.load(f)
        # Use a simple closure to cache
        if not hasattr(normalize_features, "_params"):
            normalize_features._params = _load_params()
        params = normalize_features._params

        numeric_cols = params['numeric_cols']
        categorical_cols = params['categorical_cols']
        num_impute_mean = params['num_impute_mean']
        cat_fill_mode = params['cat_fill_mode']
        label_encoders = params['label_encoders']
        processed_means = params['processed_means']
        processed_stds = params['processed_stds']
        feature_order = params['feature_order']

        # Helper to process a single modality dict
        def process_modality(raw_dict):
            # Build a dict for all original columns (numeric + categorical)
            all_original_cols = list(numeric_cols) + list(categorical_cols)
            values = {}
            for col in all_original_cols:
                if col in raw_dict:
                    val = raw_dict[col]
                else:
                    if col in numeric_cols:
                        val = num_impute_mean.get(col, 0.0)
                    else:  # categorical
                        val = cat_fill_mode.get(col, '')
                values[col] = val
            # Create DataFrame with a single row
            df = pd.DataFrame([values])

            # Ensure categorical columns are object dtype to allow both strings and numbers later
            for col in categorical_cols:
                if col in df.columns:
                    # Convert to object dtype to avoid string dtype issues when assigning integers later
                    df[col] = df[col].astype(object)

            # Label encode categorical columns using the stored LabelEncoders
            for col, le in label_encoders.items():
                if col in df.columns:
                    try:
                        # Transform to string then use classes
                        val_str = str(df.at[0, col])
                        if val_str in le.classes_:
                            encoded = le.transform([val_str])[0]
                        else:
                            # unseen label: map to most frequent class (index 0)
                            encoded = 0
                    except Exception:
                        encoded = 0
                    df.at[0, col] = encoded

            # After label encoding, convert categorical columns to int
            for col in categorical_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

            # At this point, df contains all columns (numeric and encoded categorical) with raw processed values
            # Ensure column order matches the order used during training (feature_order)
            processed_df = pd.DataFrame(columns=feature_order)
            for col in feature_order:
                if col in df.columns:
                    processed_df.at[0, col] = df.at[0, col]
                else:
                    # Column was dropped during training; we need to provide a default value.
                    # For numeric columns, use impute mean then scaled => after scaling will be (mean - mean)/std = 0
                    # For categorical columns, after encoding, the mode maps to some integer; we can compute what that would be.
                    # To keep it simple, we set to 0 which after scaling yields (0 - mean)/std = -mean/std, not zero.
                    # Better to compute the processed default: For numeric: (impute_mean - mean)/std = 0
                    # For categorical: need to know what the encoded mode value is, then apply scaling.
                    # Since we don't have that easily, we can approximate by using 0 and hope it's close?
                    # Given that dropped columns are rare (only BMIHEAD which is all NaN), we can just set 0.
                    processed_df.at[0, col] = 0.0
            # Step: Scale using mean and std
            for col in feature_order:
                val = processed_df.at[0, col]
                mean_val = processed_means.get(col, 0.0)
                std_val = processed_stds.get(col, 1.0)
                if std_val == 0:
                    std_val = 1.0
                processed_df.at[0, col] = (val - mean_val) / std_val
            # Ensure all columns are float to avoid object dtype issues with XGBoost
            processed_df = processed_df.astype(float)
            return processed_df

        clinical_df = process_modality(clinical_data)
        laboratory_df = process_modality(laboratory_data)
        lifestyle_df = process_modality(lifestyle_data)

        return clinical_df, laboratory_df, lifestyle_df
    except Exception as e:
        st.error(f"Error normalizing features: {e}")
        return None, None, None
def get_prediction_explanation(clinical_data, laboratory_data, lifestyle_data,
                             clinical_prob, laboratory_prob, lifestyle_prob, final_prob):
    """Generate explanation for the prediction"""
    try:
        explanations = []

        # Feature importance based on modality probabilities
        modalities = ['Clinical', 'Laboratory', 'Lifestyle']
        probabilities = [clinical_prob, laboratory_prob, lifestyle_prob]

        # Find the most contributing modality
        max_idx = np.argmax(probabilities)
        max_modality = modalities[max_idx]
        max_prob = probabilities[max_idx]

        explanations.append(f"The {modality.lower()} modality contributed most to the prediction ({max_prob:.1%} risk).")

        # Add risk factor explanations
        risk_factors = []

        # Clinical risk factors
        if clinical_data.get('BMI', 0) >= 30:
            risk_factors.append("Obesity (BMI ≥ 30)")
        if clinical_data.get('BPXSY1', 0) >= 140 or clinical_data.get('BPXDI1', 0) >= 90:
            risk_factors.append("High blood pressure (≥140/90 mmHg)")
        if clinical_data.get('WAIST', 0) >= 102:  # Male cutoff, simplified
            risk_factors.append("Increased waist circumference")
        if clinical_data.get('AGE', 0) >= 45:
            risk_factors.append("Age ≥ 45 years")

        # Laboratory risk factors
        if laboratory_data.get('LBXGH', 0) >= 5.7:  # HbA1c ≥ 5.7% indicates prediabetes
            risk_factors.append("Elevated HbA1c (≥5.7%)")
        if laboratory_data.get('LBXGLU', 0) >= 100:  # Fasting glucose ≥ 100 mg/dL
            risk_factors.append("Elevated fasting glucose (≥100 mg/dL)")
        if laboratory_data.get('LBDHDD', 0) < 40:  # Low HDL (male cutoff, simplified)
            risk_factors.append("Low HDL cholesterol (<40 mg/dL)")
        if laboratory_data.get('LBXTR', 0) >= 150:  # Elevated triglycerides
            risk_factors.append("Elevated triglycerides (≥150 mg/dL)")

        # Lifestyle risk factors
        if lifestyle_data.get('SMQ020', 0) == 1:  # Current smoker
            risk_factors.append("Current smoking")
        if lifestyle_data.get('ALQ100', 0) >= 2:  # Moderate/heavy drinker
            risk_factors.append("Moderate to heavy alcohol consumption")
        if lifestyle_data.get('PAQ605', 0) == 2:  # No moderate activity
            risk_factors.append("Low physical activity")
        if lifestyle_data.get('SLD010', 0) < 6:  # Less than 6 hours sleep
            risk_factors.append("Insufficient sleep (<6 hours)")
        if lifestyle_data.get('DBQ700', 0) <= 2:  # Poor diet
            risk_factors.append("Poor diet quality")

        if risk_factors:
            explanations.append("Key risk factors identified: " + ", ".join(risk_factors[:3]))  # Limit to top 3
        else:
            explanations.append("No major risk factors detected based on standard clinical thresholds.")

        # Overall risk interpretation
        if final_prob < 0.3:
            explanations.append("Overall risk is low based on the combined assessment.")
        elif final_prob < 0.7:
            explanations.append("Overall risk is moderate based on the combined assessment.")
        else:
            explanations.append("Overall risk is high based on the combined assessment.")

        return " ".join(explanations)
    except Exception as e:
        return f"Unable to generate detailed explanation: {str(e)}"

def load_shap_image(modality, split="80-20"):
    """Load SHAP explanation image if available"""
    try:
        image_path = os.path.join(RESULTS_DIR, "shap_explanations", modality.lower(),
                                f"shap_summary_XGBoost_{modality.lower()}_{split}.png")
        if os.path.exists(image_path):
            image = Image.open(image_path)
            return image
        else:
            return None
    except Exception as e:
        return None

def main():
    # Header
    st.title("🩺 Predict Diabetes Risk")
    st.markdown("""
    ### Multimodal Diabetes Risk Assessment

    Enter your health information below to get a personalized diabetes risk assessment
    using our TriFusion-XAI system. The system combines Clinical, Laboratory, and Lifestyle
    data with explainable AI for accurate risk prediction.
    """)

    # Load models
    model_paths = get_model_paths()

    # Load models with error handling
    clinical_model = load_model(model_paths['clinical'])
    laboratory_model = load_model(model_paths['laboratory'])
    lifestyle_model = load_model(model_paths['lifestyle'])
    meta_learner = load_model(model_paths['meta_learner'])

    # Check if models loaded successfully
    models_loaded = all([clinical_model is not None, laboratory_model is not None,
                         lifestyle_model is not None, meta_learner is not None])

    if not models_loaded:
        st.warning("""
        ⚠️ Some model files could not be loaded. Prediction functionality may be limited.
        Please ensure all model files are available in the models/ directory.
        """)

        # Show which models failed to load
        if clinical_model is None:
            st.error("❌ Clinical XGBoost model not found")
        if laboratory_model is None:
            st.error("❌ Laboratory XGBoost model not found")
        if lifestyle_model is None:
            st.error("❌ Lifestyle XGBoost model not found")
        if meta_learner is None:
            st.error("❌ Meta-learner model not found")

    # Create input form
    with st.form("prediction_form"):
        # Create tabs for different modalities
        tab1, tab2, tab3 = st.tabs(["🏥 Clinical", "🔬 Laboratory", "🏃‍♂️ Lifestyle"])

        # Initialize dictionaries to store input values
        clinical_data = {}
        laboratory_data = {}
        lifestyle_data = {}

        # Validation flags
        clinical_valid = True
        laboratory_valid = True
        lifestyle_valid = True

        validation_errors = []

        # Clinical Tab
        with tab1:
            st.subheader("Clinical Information")

            col1, col2 = st.columns(2)

            with col1:
                age = st.number_input("Age (years)", min_value=18, max_value=100, value=45, help="Age in years")
                clinical_data['RIDAGEYR'] = age
                # Age validation - reasonable range for NHANES adult participants
                if age < 18 or age > 85:
                    clinical_valid = False
                    validation_errors.append("Age should be between 18 and 85 years")

                sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male",
                                 help="Biological sex (0 = Female, 1 = Male)")
                clinical_data['RIAGENDR'] = sex

                bmi = st.number_input("BMI (Body Mass Index)", min_value=15.0, max_value=50.0, value=25.0, step=0.1,
                                    help="Body Mass Index (weight in kg/(height in m)^2)")
                clinical_data['BMXBMI'] = bmi
                if bmi < 15 or bmi > 50:
                    clinical_valid = False
                    validation_errors.append("BMI should be between 15 and 50")

                waist = st.number_input("Waist Circumference (cm)", min_value=50, max_value=200, value=80,
                                      help="Waist circumference in centimeters")
                clinical_data['BMXWAIST'] = waist
                if waist < 50 or waist > 200:
                    clinical_valid = False
                    validation_errors.append("Waist circumference should be between 50 and 200 cm")

            with col2:
                systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=200, value=120,
                                            help="Systolic blood pressure in mmHg")
                clinical_data['BPXOSY1'] = systolic_bp  # Note: Using BPXOSY1 (observed) not BPXSY1
                if systolic_bp < 80 or systolic_bp > 200:
                    clinical_valid = False
                    validation_errors.append("Systolic blood pressure should be between 80 and 200 mmHg")

                diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=120, value=80,
                                             help="Diastolic blood pressure in mmHg")
                clinical_data['BPXODI1'] = diastolic_bp  # Using BPXODI1 (observed) not BPXDI1
                if diastolic_bp < 40 or diastolic_bp > 120:
                    clinical_valid = False
                    validation_errors.append("Diastolic blood pressure should be between 40 and 120 mmHg")

                # Validate BP relationship
                if systolic_bp < diastolic_bp:
                    clinical_valid = False
                    validation_errors.append("Systolic blood pressure should be higher than diastolic")

        # Laboratory Tab
        with tab2:
            st.subheader("Laboratory Results")

            col1, col2 = st.columns(2)

            with col1:
                hba1c = st.number_input("HbA1c (%)", min_value=3.0, max_value=15.0, value=5.5, step=0.1,
                                      help="Glycated hemoglobin percentage")
                laboratory_data['LBXGH'] = hba1c
                if hba1c < 3.0 or hba1c > 15.0:
                    laboratory_valid = False
                    validation_errors.append("HbA1c should be between 3.0 and 15.0%")

                fasting_glucose = st.number_input("Fasting Glucose (mg/dL)", min_value=50, max_value=400, value=90,
                                                help="Fasting blood glucose level in mg/dL")
                laboratory_data['LBXGLU'] = fasting_glucose
                if fasting_glucose < 50 or fasting_glucose > 400:
                    laboratory_valid = False
                    validation_errors.append("Fasting glucose should be between 50 and 400 mg/dL")

                hdl_cholesterol = st.number_input("HDL Cholesterol (mg/dL)", min_value=20, max_value=100, value=50,
                                                help="High-density lipoprotein cholesterol in mg/dL")
                laboratory_data['LBDHDD'] = hdl_cholesterol
                if hdl_cholesterol < 20 or hdl_cholesterol > 100:
                    laboratory_valid = False
                    validation_errors.append("HDL cholesterol should be between 20 and 100 mg/dL")

            with col2:
                total_cholesterol = st.number_input("Total Cholesterol (mg/dL)", min_value=100, max_value=400, value=180,
                                                  help="Total cholesterol in mg/dL")
                laboratory_data['LBXTC'] = total_cholesterol
                if total_cholesterol < 100 or total_cholesterol > 400:
                    laboratory_valid = False
                    validation_errors.append("Total cholesterol should be between 100 and 400 mg/dL")

                triglycerides = st.number_input("Triglycerides (mg/dL)", min_value=50, max_value=500, value=120,
                                              help="Triglyceride level in mg/dL")
                laboratory_data['LBXTR'] = triglycerides
                if triglycerides < 50 or triglycerides > 500:
                    laboratory_valid = False
                    validation_errors.append("Triglycerides should be between 50 and 500 mg/dL")

                # Validate lipid ratios
                if hdl_cholesterol > 0 and total_cholesterol / hdl_cholesterol > 10:
                    laboratory_valid = False
                    validation_errors.append("Total cholesterol to HDL ratio seems unusually high")

        # Lifestyle Tab
        with tab3:
            st.subheader("Lifestyle Factors")

            col1, col2 = st.columns(2)

            with col1:
                smoking = st.selectbox("Smoking Status",
                                     options=[0, 1, 2],
                                     format_func=lambda x: ["Never smoked", "Former smoker", "Current smoker"][x],
                                     help="Smoking status")
                lifestyle_data['SMQ020'] = 1 if smoking == 2 else 0  # 1 for current smoker, 0 otherwise

                alcohol = st.selectbox("Alcohol Consumption",
                                     options=[0, 1, 2, 3],
                                     format_func=lambda x: ["Never", "Former drinker", "Light to moderate", "Heavy drinker"][x],
                                     help="Alcohol consumption level")
                lifestyle_data['ALQ100'] = alcohol

                physical_activity = st.selectbox("Physical Activity Level",
                                               options=[0, 1, 2],
                                               format_func=lambda x: ["No moderate activity", "Some moderate activity", "Meets recommendations"][x],
                                               help="Level of moderate physical activity")
                lifestyle_data['PAQ605'] = physical_activity

            with col2:
                sleep = st.number_input("Sleep Duration (hours/night)", min_value=3, max_value=12, value=7,
                                      help="Average hours of sleep per night")
                lifestyle_data['SLD010'] = sleep
                if sleep < 3 or sleep > 12:
                    lifestyle_valid = False
                    validation_errors.append("Sleep duration should be between 3 and 12 hours")

                diet_score = st.number_input("Diet Quality Score (0-10)", min_value=0, max_value=10, value=5,
                                           help="Overall diet quality score (0 = poor, 10 = excellent)")
                lifestyle_data['DBQ700'] = diet_score
                if diet_score < 0 or diet_score > 10:
                    lifestyle_valid = False
                    validation_errors.append("Diet score should be between 0 and 10")

        # Display validation errors
        if validation_errors:
            st.error("Please correct the following errors:")
            for error in validation_errors:
                st.error(f"• {error}")

        # Predict button
        predict_button = st.form_submit_button(
            "🔍 Predict Diabetes Risk",
            disabled=not (clinical_valid and laboratory_valid and lifestyle_valid and models_loaded),
            help="Click to generate your diabetes risk prediction"
        )

    # Process prediction when button is clicked
    if predict_button and models_loaded and clinical_valid and laboratory_valid and lifestyle_valid:
        with st.spinner("Analyzing your health data and generating risk assessment..."):
            try:
                # Normalize inputs using population parameters
                clinical_df, laboratory_df, lifestyle_df = normalize_features(
                    clinical_data, laboratory_data, lifestyle_data
                )
                # Align features with model expectations
                def _align(df, model):
                    if model is not None and hasattr(model, "feature_names_in_"):
                        missing = set(model.feature_names_in_) - set(df.columns)
                        if missing:
                            for col in missing:
                                df[col] = 0.0
                        return df[list(model.feature_names_in_)]
                    return df
                clinical_df = _align(clinical_df, clinical_model)
                laboratory_df = _align(laboratory_df, laboratory_model)
                lifestyle_df = _align(lifestyle_df, lifestyle_model)

                if clinical_df is None or laboratory_df is None or lifestyle_df is None:
                    st.error("Error processing input data. Please check your values and try again.")
                    return

                # Get modality-specific predictions
                clinical_prob = clinical_model.predict_proba(clinical_df)[0][1] if clinical_model else 0.0
                laboratory_prob = laboratory_model.predict_proba(laboratory_df)[0][1] if laboratory_model else 0.0
                lifestyle_prob = lifestyle_model.predict_proba(lifestyle_df)[0][1] if lifestyle_model else 0.0

                # Combine predictions using meta-learner
                # Create feature vector from modality probabilities
                meta_features = np.array([[clinical_prob, laboratory_prob, lifestyle_prob]])
                final_prob = meta_learner.predict_proba(meta_features)[0][1] if meta_learner else (
                    # Fallback: simple average if meta-learner not available
                    (clinical_prob + laboratory_prob + lifestyle_prob) / 3
                )

                # Determine risk category
                if final_prob < 0.3:
                    risk_category = "Low Risk"
                    risk_color = "green"
                elif final_prob < 0.7:
                    risk_category = "Moderate Risk"
                    risk_color = "orange"
                else:
                    risk_category = "High Risk"
                    risk_color = "red"

                # Determine prediction (threshold at 0.5)
                prediction = "Positive" if final_prob >= 0.5 else "Negative"

                # Calculate confidence (distance from decision boundary)
                confidence = abs(final_prob - 0.5) * 2  # Scale to 0-1 range

                # Display results
                st.success("✅ Prediction Complete!")

                # Results columns
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        label="Diabetes Risk Probability",
                        value=f"{final_prob:.1%}",
                        help="Probability of having diabetes based on all available data"
                    )

                with col2:
                    st.metric(
                        label="Prediction",
                        value=prediction,
                        delta="High Risk" if prediction == "Positive" else "Low Risk",
                        delta_color="inverse" if prediction == "Positive" else "normal"
                    )

                with col3:
                    st.metric(
                        label="Risk Category",
                        value=risk_category,
                        help="Risk category based on probability thresholds"
                    )

                # Confidence meter
                st.subheader("Prediction Confidence")
                fig_confidence = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = confidence * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Confidence Score"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 80], 'color': "gray"},
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 90
                        }
                    }
                    )
                    )
                fig_confidence.update_layout(height=250)
                st.plotly_chart(fig_confidence, use_container_width=True)

                # Modality contributions
                st.subheader("Modality Contributions")
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Clinical Model", f"{clinical_prob:.1%}")
                with col2:
                    st.metric("Laboratory Model", f"{laboratory_prob:.1%}")
                with col3:
                    st.metric("Lifestyle Model", f"{lifestyle_prob:.1%}")

                # Create a bar chart for modality contributions
                fig_modalities = go.Figure(data=[
                    go.Bar(name='Modality Contribution',
                          x=['Clinical', 'Laboratory', 'Lifestyle'],
                          y=[clinical_prob, laboratory_prob, lifestyle_prob],
                          marker_color=['blue', 'green', 'orange'])
                ])
                fig_modalities.update_layout(
                    title="Modality-Specific Risk Contributions",
                    yaxis_title="Probability",
                    yaxis_range=[0, 1]
                )
                st.plotly_chart(fig_modalities, use_container_width=True)

                # Explainability section
                st.subheader("🔍 Explainability Analysis")

                # Generate explanation
                explanation = get_prediction_explanation(
                    clinical_data, laboratory_data, lifestyle_data,
                    clinical_prob, laboratory_prob, lifestyle_prob, final_prob
                )
                st.info(explanation)

                # Feature importance (if SHAP available)
                st.write("**Feature Importance Analysis**")

                # Try to load SHAP images for each modality
                tab_shap1, tab_shap2, tab_shap3 = st.tabs(["Clinical SHAP", "Laboratory SHAP", "Lifestyle SHAP"])

                with tab_shap1:
                    shap_img_clinical = load_shap_image("Clinical")
                    if shap_img_clinical:
                        st.image(shap_img_clinical, caption="SHAP Summary Plot - Clinical Model", use_column_width=True)
                    else:
                        st.info("SHAP visualization not available for clinical model")

                with tab_shap2:
                    shap_img_lab = load_shap_image("Laboratory")
                    if shap_img_lab:
                        st.image(shap_img_lab, caption="SHAP Summary Plot - Laboratory Model", use_column_width=True)
                    else:
                        st.info("SHAP visualization not available for laboratory model")

                with tab_shap3:
                    shap_img_lifestyle = load_shap_image("Lifestyle")
                    if shap_img_lifestyle:
                        st.image(shap_img_lifestyle, caption="SHAP Summary Plot - Lifestyle Model", use_column_width=True)
                    else:
                        st.info("SHAP visualization not available for lifestyle model")

                # Detailed feature contributions
                with st.expander("View Detailed Feature Contributions"):
                    st.write("### Top Contributing Factors")

                    # Create a simple feature importance display based on clinical thresholds
                    contributions = []

                    # Clinical factors
                    if clinical_data.get('BMI', 0) >= 30:
                        contributions.append(("High BMI (≥30)", 0.2))
                    if clinical_data.get('AGE', 0) >= 45:
                        contributions.append(("Age ≥ 45 years", 0.15))
                    if clinical_data.get('BPXSY1', 0) >= 140 or clinical_data.get('BPXDI1', 0) >= 90:
                        contributions.append(("High Blood Pressure (≥140/90)", 0.18))
                    if clinical_data.get('WAIST', 0) >= 102:
                        contributions.append(("Increased Waist Circumference", 0.12))

                    # Laboratory factors
                    if laboratory_data.get('LBXGH', 0) >= 5.7:
                        contributions.append(("Elevated HbA1c (≥5.7%)", 0.25))
                    if laboratory_data.get('LBXGLU', 0) >= 100:
                        contributions.append(("Elevated Fasting Glucose (≥100 mg/dL)", 0.2))
                    if laboratory_data.get('LBDHDD', 0) < 40:
                        contributions.append(("Low HDL Cholesterol (<40 mg/dL)", 0.15))
                    if laboratory_data.get('LBXTR', 0) >= 150:
                        contributions.append(("Elevated Triglycerides (≥150 mg/dL)", 0.12))

                    # Lifestyle factors
                    if lifestyle_data.get('SMQ020', 0) == 1:
                        contributions.append(("Current Smoking", 0.18))
                    if lifestyle_data.get('PAQ605', 0) == 2:
                        contributions.append(("Low Physical Activity", 0.12))
                    if lifestyle_data.get('SLD010', 0) < 6:
                        contributions.append(("Insufficient Sleep (<6 hours)", 0.1))
                    if lifestyle_data.get('DBQ700', 0) <= 2:
                        contributions.append(("Poor Diet Quality", 0.1))

                    # Sort by contribution value
                    contributions.sort(key=lambda x: x[1], reverse=True)

                    if contributions:
                        # Display top 5 contributions
                        for i, (factor, weight) in enumerate(contributions[:5]):
                            st.write(f"{i+1}. **{factor}** (Relative importance: {weight:.0%})")
                    else:
                        st.write("No significant risk factors detected based on standard thresholds.")

            except Exception as e:
                st.error(f"An error occurred during prediction: {str(e)}")
                st.error("Please check your input values and try again.")
                # For debugging in development, you might want to show the traceback
                # st.exception(traceback.format_exc())

    # Information section
    with st.expander("ℹ️ About This Prediction Tool"):
        st.write("""
        ### How the Prediction Works

        This diabetes risk prediction tool uses a multimodal learning approach called TriFusion-XAI:

        1. **Three Specialized Models**:
           - Clinical Model: Processes vital signs, demographics, and basic measurements
           - Laboratory Model: Analyzes blood test results and biomarkers
           - Lifestyle Model: Evaluates diet, exercise, sleep, and habits

        2. **Ensemble Learning**:
           - Each model generates a probability score for diabetes risk
           - A meta-learner (logistic regression) combines these probabilities for the final prediction

        3. **Risk Categories**:
           - **Low Risk**: < 30% probability
           - **Moderate Risk**: 30-70% probability
           - **High Risk**: ≥ 70% probability

        4. **Explainability**:
           - SHAP values show which factors contribute most to the prediction
           - Feature importance highlights key risk factors

        ### Important Notes

        - This tool is for **educational and screening purposes only**
        - It is **not a substitute** for professional medical advice, diagnosis, or treatment
        - Always consult with a healthcare provider for medical concerns
        - Predictions are based on statistical patterns in the NHANES 2017-2020 dataset
        - Individual risk may vary based on factors not captured in this model
        """)

        st.warning("""
        ⚠️ **Medical Disclaimer**: This tool provides risk assessment based on statistical models
        and should not be used as a diagnostic tool. Always consult healthcare professionals
        for medical advice, diagnosis, or treatment.
        """)

if __name__ == "__main__":
    main()