import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from PIL import Image
import base64
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page configuration
st.set_page_config(
    page_title="TriFusion-XAI: Diabetes Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# Helper functions to load data
@st.cache_data
def load_json(filepath):
    """Load JSON file"""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading {filepath}: {e}")
        return {}

@st.cache_data
def load_csv(filepath):
    """Load CSV file"""
    try:
        return pd.read_csv(filepath)
    except Exception as e:
        st.error(f"Error loading {filepath}: {e}")
        return pd.DataFrame()

@st.cache_data
def load_image(filepath):
    """Load and return image as base64"""
    try:
        with open(filepath, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception as e:
        st.error(f"Error loading image {filepath}: {e}")
        return None

# Load available data
def load_available_data():
    """Load all available results and model information"""
    data = {}

    # Load evaluation results
    data['baseline_results'] = load_json(os.path.join(RESULTS_DIR, "baseline_model_results.json"))
    data['fusion_results'] = load_json(os.path.join(RESULTS_DIR, "fusion_results.json"))
    data['xgboost_results'] = load_json(os.path.join(RESULTS_DIR, "xgboost_results.json"))
    data['xgboost_hyperparams'] = load_json(os.path.join(RESULTS_DIR, "xgboost_best_hyperparameters.json"))
    data['comprehensive_evaluation'] = load_json(os.path.join(RESULTS_DIR, "evaluation", "comprehensive_evaluation_results.json"))

    # Get available modalities and splits from the results
    modalities = ['clinical', 'laboratory', 'lifestyle']
    splits = ['50-50', '70-30', '75-25', '80-20', '90-10']

    data['modalities'] = modalities
    data['splits'] = splits

    return data

# Main application
def main():
    # Title and description
    st.title("🏥 TriFusion-XAI: Diabetes Prediction System")
    st.markdown("""
    ### Explainable AI for Early Type 2 Diabetes Prediction using NHANES 2017-2020 Data

    This application provides an interactive interface to explore the TriFusion-XAI system,
    which uses multimodal learning (Clinical, Laboratory, Lifestyle data) with explainable AI
    for early detection of Type 2 Diabetes.
    """)

    # Load data
    data = load_available_data()

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a section",
        ["Overview", "Predict Diabetes Risk", "Model Performance", "SHAP Explanations", "Model Comparison", "Data Explorer"]
    )

    if page == "Overview":
        show_overview(data)
    elif page == "Predict Diabetes Risk":
        # Import and run the prediction page
        from pages.Predict_Diabetes import main as predict_main
        predict_main()
    elif page == "Model Performance":
        show_model_performance(data)
    elif page == "SHAP Explanations":
        show_shap_explanations(data)
    elif page == "Model Comparison":
        show_model_comparison(data)
    elif page == "Data Explorer":
        show_data_explorer(data)

def show_overview(data):
    """Display project overview"""
    st.header("Project Overview")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("About TriFusion-XAI")
        st.write("""
        TriFusion-XAI is a machine learning system designed for early prediction of Type 2 Diabetes
        using multimodal data from the National Health and Nutrition Examination Survey (NHANES) 2017-2020.

        **Key Features:**
        - **Multimodal Learning**: Combines Clinical, Laboratory, and Lifestyle data
        - **Multiple Models**: Includes baseline models (Logistic Regression, Decision Tree, Random Forest),
          optimized XGBoost, and late-fusion stacking approach
        - **Explainable AI**: Uses SHAP (SHapley Additive exPlanations) for model interpretability
        - **Comprehensive Evaluation**: Assesses performance across multiple metrics and data splits
        """)

        st.subheader("System Architecture")
        st.write("""
        1. **Data Processing**: NHANES 2017-2020 data cleaned and processed into three modalities
        2. **Model Training**:
           - Baseline models trained on each modality
           - XGBoost hyperparameter optimization using Optuna
           - Late-fusion stacking with logistic regression meta-learner
        3. **Evaluation**: Comprehensive assessment using accuracy, precision, recall, F1, and ROC-AUC
        4. **Explainability**: SHAP values computed for model interpretation
        """)

    with col2:
        st.subheader("Dataset Statistics")
        # Try to load some basic stats
        try:
            # Load a sample of the processed data to get basic stats
            sample_data = load_csv(os.path.join(DATA_DIR, "clinical_processed.csv"))
            if not sample_data.empty:
                st.metric("Total Samples", len(sample_data))
                st.metric("Features", len(sample_data.columns) - 1)  # Exclude SEQN if present
            else:
                # Fallback to known values from the summary
                st.metric("Total Samples", "15,560")
                st.metric("Modalities", "3")
                st.metric("Features per Modality", "~90 (Clinical), 17 (Laboratory), 91 (Lifestyle)")
        except:
            st.metric("Total Samples", "15,560")
            st.metric("Modalities", "3")
            st.metric("Features per Modality", "~90 (Clinical), 17 (Laboratory), 91 (Lifestyle)")

        st.subheader("Available Models")
        st.write("""
        - **Baseline Models**: Logistic Regression, Decision Tree, Random Forest
        - **Optimized Model**: XGOptimal (XGBoost with Optuna hyperparameter tuning)
        - **Fusion Model**: Late-fusion stacking with logistic regression meta-learner
        """)

def show_model_performance(data):
    """Display model performance metrics"""
    st.header("Model Performance Analysis")

    # Select modality and metric
    col1, col2, col3 = st.columns(3)

    with col1:
        modality = st.selectbox("Select Modality", data['modalities'])

    with col2:
        model_type = st.selectbox("Select Model Type",
                                ["Baseline Models", "XGBoost", "Fusion Model"])

    with col3:
        metric = st.selectbox("Select Metric", ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])

    # Map metric to JSON key
    metric_map = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1-Score": "f1",
        "ROC-AUC": "roc_auc"
    }
    metric_key = metric_map[metric]

    # Get split selection
    selected_split = st.selectbox("Select Train-Test Split", data['splits'])

    # Display performance based on selection
    if model_type == "Baseline Models":
        st.subheader(f"Baseline Models Performance - {modality.capitalize()} ({selected_split} split)")

        # Create a comparison chart for baseline models
        models = ['LogisticRegression', 'DecisionTree', 'RandomForest']
        values = []

        for model in models:
            if modality in data['baseline_results'] and selected_split in data['baseline_results'][modality]:
                model_data = data['baseline_results'][modality][selected_split]
                # Handle the nested structure in baseline results
                if isinstance(model_data, dict) and model in model_data:
                    values.append(model_data[model].get(metric_key, 0))
                else:
                    # Try alternative structure
                    values.append(model_data.get(metric_key, 0) if isinstance(model_data, dict) else 0)
            else:
                values.append(0)

        if any(v > 0 for v in values):
            fig = px.bar(
                x=models,
                y=values,
                title=f"{metric} Comparison for {modality.capitalize()} Modality ({selected_split})",
                labels={'x': 'Model', 'y': metric}
            )
            st.plotly_chart(fig, use_container_width=True)

            # Display values in a table
            df = pd.DataFrame({
                'Model': models,
                metric: values
            })
            st.dataframe(df.style.highlight_max(axis=0))
        else:
            st.warning(f"No baseline model data available for {modality} ({selected_split})")

    elif model_type == "XGBoost":
        st.subheader(f"XGBoost Performance - {modality.capitalize()} ({selected_split} split)")

        if (modality in data['xgboost_results'] and
            selected_split in data['xgboost_results'][modality]):
            model_data = data['xgboost_results'][modality][selected_split]
            value = model_data.get(metric_key, 0)

            # Create a gauge chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = value * 100,  # Convert to percentage
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': f"{metric} for XGBoost<br><span style='font-size:0.8em;color:gray'>{modality.capitalize()} ({selected_split})</span>"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'threshold': 90
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)

            # Display the value
            st.metric(label=f"{metric} Score", value=f"{value:.4f}")

            # Show hyperparameters if available
            if (modality in data['xgboost_hyperparams'] and
                selected_split in data['xgboost_hyperparams'][modality]):
                with st.expander("View Optimal Hyperparameters"):
                    params = data['xgboost_hyperparams'][modality][selected_split]
                    st.json(params)
        else:
            st.warning(f"No XGBoost data available for {modality} ({selected_split})")

    else:  # Fusion Model
        st.subheader(f"Fusion Model Performance - {modality.capitalize()} ({selected_split} split)")

        if (modality in data['fusion_results'] and
            selected_split in data['fusion_results'][modality]):
            model_data = data['fusion_results'][modality][selected_split]
            # Handle the nested structure in fusion results
            if isinstance(model_data, dict) and 'Fusion' in model_data:
                value = model_data['Fusion'].get(metric_key, 0)
            else:
                # For flattened structure
                value = model_data.get(metric_key, 0)

            # Create a gauge chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = value * 100,  # Convert to percentage
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': f"{metric} for Fusion Model<br><span style='font-size:0.8em;color:gray'>{modality.capitalize()} ({selected_split})</span>"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "purple"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'threshold': 90
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)

            # Display the value
            st.metric(label=f"{metric} Score", value=f"{value:.4f}")
        else:
            st.warning(f"No fusion model data available for {modality} ({selected_split})")

def show_shap_explanations(data):
    """Display SHAP explanations"""
    st.header("SHAP Explainability Analysis")

    st.write("""
    SHAP (SHapley Additive exPlanations) provides insights into feature importance
    and how each feature contributes to the model's predictions.
    """)

    # Select modality, model, and split
    col1, col2, col3 = st.columns(3)

    with col1:
        modality = st.selectbox("Select Modality", data['modalities'], key="shap_modality")

    with col2:
        model_type = st.selectbox("Select Model Type",
                                ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "Fusion"],
                                key="shap_model")

    with col3:
        selected_split = st.selectbox("Select Train-Test Split", data['splits'], key="shap_split")

    # Construct the expected image path
    image_filename = f"shap_summary_{model_type.lower().replace(' ', '_')}_{modality}_{selected_split}.png"
    image_path = os.path.join(RESULTS_DIR, "shap_explanations", modality, image_filename)

    # Check if image exists
    if os.path.exists(image_path):
        st.subheader(f"SHAP Summary Plot: {model_type} - {modality.capitalize()} ({selected_split})")

        # Display the image
        image = Image.open(image_path)
        st.image(image, use_column_width=True)

        # Provide interpretation help
        with st.expander("How to interpret SHAP plots"):
            st.write("""
            - **Feature Importance**: Features are ranked by their average absolute SHAP value (importance)
            - **Impact on Prediction**:
              - Red SHAP values increase the prediction (higher probability of diabetes)
              - Blue SHAP values decrease the prediction (lower probability of diabetes)
            - **Spread**: Shows the range of SHAP values for each feature across different samples
            - **Position**: Features higher on the plot have greater impact on the model's output
            """)
    else:
        st.warning(f"SHAP plot not found for {model_type} - {modality} ({selected_split})")
        st.info("Available SHAP plots:")

        # List available SHAP plots
        shap_dir = os.path.join(RESULTS_DIR, "shap_explanations", modality)
        if os.path.exists(shap_dir):
            files = [f for f in os.listdir(shap_dir) if f.endswith('.png')]
            if files:
                for f in sorted(files):
                    st.write(f"- {f}")
            else:
                st.write("No SHAP plots found in this directory.")
        else:
            st.write("SHAP directory not found.")

def show_model_comparison(data):
    """Display model comparisons across modalities and splits"""
    st.header("Model Comparison Analysis")

    # Comparison type
    comparison_type = st.selectbox(
        "Select Comparison Type",
        ["Model Performance Across Modalities",
         "Model Performance Across Splits",
         "Best Models by Modality"]
    )

    if comparison_type == "Model Performance Across Modalities":
        st.subheader("Model Performance Comparison Across Modalities")

        # Select model and metric
        model_type = st.selectbox("Select Model Type",
                                ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "Fusion"])
        metric = st.selectbox("Select Metric", ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
        metric_key = {
            "Accuracy": "accuracy",
            "Precision": "precision",
            "Recall": "recall",
            "F1-Score": "f1",
            "ROC-AUC": "roc_auc"
        }[metric]

        # Select split
        selected_split = st.selectbox("Select Train-Test Split", data['splits'], key="comp_split")

        # Collect data for each modality
        modalities = data['modalities']
        values = []

        for mod in modalities:
            value = 0
            if model_type == "LogisticRegression" and mod in data['baseline_results']:
                if selected_split in data['baseline_results'][mod]:
                    model_data = data['baseline_results'][mod][selected_split]
                    if isinstance(model_data, dict):
                        if 'LogisticRegression' in model_data:
                            value = model_data['LogisticRegression'].get(metric_key, 0)
                        else:
                            value = model_data.get(metric_key, 0)
            elif model_type == "DecisionTree" and mod in data['baseline_results']:
                if selected_split in data['baseline_results'][mod]:
                    model_data = data['baseline_results'][mod][selected_split]
                    if isinstance(model_data, dict):
                        if 'DecisionTree' in model_data:
                            value = model_data['DecisionTree'].get(metric_key, 0)
                        else:
                            value = model_data.get(metric_key, 0)
            elif model_type == "RandomForest" and mod in data['baseline_results']:
                if selected_split in data['baseline_results'][mod]:
                    model_data = data['baseline_results'][mod][selected_split]
                    if isinstance(model_data, dict):
                        if 'RandomForest' in model_data:
                            value = model_data['RandomForest'].get(metric_key, 0)
                        else:
                            value = model_data.get(metric_key, 0)
            elif model_type == "XGBoost" and mod in data['xgboost_results']:
                if selected_split in data['xgboost_results'][mod]:
                    model_data = data['xgboost_results'][mod][selected_split]
                    value = model_data.get(metric_key, 0)
            elif model_type == "Fusion" and mod in data['fusion_results']:
                if selected_split in data['fusion_results'][mod]:
                    model_data = data['fusion_results'][mod][selected_split]
                    # Handle the nested structure in fusion results
                    if isinstance(model_data, dict) and 'Fusion' in model_data:
                        value = model_data['Fusion'].get(metric_key, 0)
                    else:
                        # For flattened structure
                        value = model_data.get(metric_key, 0)

            values.append(value)

        if any(v > 0 for v in values):
            fig = px.bar(
                x=modalities,
                y=values,
                title=f"{metric} Comparison: {model_type} Across Modalities ({selected_split})",
                labels={'x': 'Modality', 'y': metric},
                color=values,
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig, use_container_width=True)

            # Display as table
            df = pd.DataFrame({
                'Modality': [m.capitalize() for m in modalities],
                metric: values
            })
            st.dataframe(
                df.style.background_gradient(cmap='viridis', subset=[metric])
                .format({metric: '{:.4f}'})
            )
        else:
            st.warning(f"No data available for {model_type} ({selected_split})")

    elif comparison_type == "Model Performance Across Splits":
        st.subheader("Model Performance Across Different Train-Test Splits")

        # Select modality and model
        modality = st.selectbox("Select Modality", data['modalities'], key="comp_modality")
        model_type = st.selectbox("Select Model Type",
                                ["LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "Fusion"],
                                key="comp_model")
        metric = st.selectbox("Select Metric", ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
        metric_key = {
            "Accuracy": "accuracy",
            "Precision": "precision",
            "Recall": "recall",
            "F1-Score": "f1",
            "ROC-AUC": "roc_auc"
        }[metric]

        # Collect data for each split
        splits = data['splits']
        values = []

        for split in splits:
            value = 0
            if model_type == "LogisticRegression" and modality in data['baseline_results']:
                if split in data['baseline_results'][modality]:
                    model_data = data['baseline_results'][modality][split]
                    if isinstance(model_data, dict):
                        if 'LogisticRegression' in model_data:
                            value = model_data['LogisticRegression'].get(metric_key, 0)
                        else:
                            value = model_data.get(metric_key, 0)
            elif model_type == "DecisionTree" and modality in data['baseline_results']:
                if split in data['baseline_results'][modality]:
                    model_data = data['baseline_results'][modality][split]
                    if isinstance(model_data, dict):
                        if 'DecisionTree' in model_data:
                            value = model_data['DecisionTree'].get(metric_key, 0)
                        else:
                            value = model_data.get(metric_key, 0)
            elif model_type == "RandomForest" and modality in data['baseline_results']:
                if split in data['baseline_results'][modality]:
                    model_data = data['baseline_results'][modality][split]
                    if isinstance(model_data, dict):
                        if 'RandomForest' in model_data:
                            value = model_data['RandomForest'].get(metric_key, 0)
                        else:
                            value = model_data.get(metric_key, 0)
            elif model_type == "XGBoost" and modality in data['xgboost_results']:
                if split in data['xgboost_results'][modality]:
                    model_data = data['xgboost_results'][modality][split]
                    value = model_data.get(metric_key, 0)
            elif model_type == "Fusion" and modality in data['fusion_results']:
                if split in data['fusion_results'][modality]:
                    model_data = data['fusion_results'][modality][split]
                    value = model_data.get(metric_key, 0)

            values.append(value)

        if any(v > 0 for v in values):
            fig = px.line(
                x=splits,
                y=values,
                title=f"{metric} Trend: {model_type} for {modality.capitalize()} Modality",
                labels={'x': 'Train-Test Split', 'y': metric},
                markers=True
            )
            fig.update_layout(xaxis={'type': 'category'})
            st.plotly_chart(fig, use_container_width=True)

            # Display as table
            df = pd.DataFrame({
                'Split': splits,
                metric: values
            })
            st.dataframe(
                df.style.background_gradient(cmap='blues', subset=[metric])
                .format({metric: '{:.4f}'})
            )
        else:
            st.warning(f"No data available for {modality} - {model_type}")

    else:  # Best Models by Modality
        st.subheader("Best Performing Models by Modality")

        metric = st.selectbox("Select Metric for Ranking",
                            ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                            key="best_metric")
        metric_key = {
            "Accuracy": "accuracy",
            "Precision": "precision",
            "Recall": "recall",
            "F1-Score": "f1",
            "ROC-AUC": "roc_auc"
        }[metric]

        # For each modality, find the best model and split
        results = []

        for modality in data['modalities']:
            best_score = 0
            best_model = ""
            best_split = ""

            # Check all model types
            model_types = [
                ('LogisticRegression', 'baseline_results'),
                ('DecisionTree', 'baseline_results'),
                ('RandomForest', 'baseline_results'),
                ('XGBoost', 'xgboost_results'),
                ('Fusion', 'fusion_results')
            ]

            for model_name, result_key in model_types:
                if modality in data[result_key]:
                    for split in data['splits']:
                        if split in data[result_key][modality]:
                            model_data = data[result_key][modality][split]
                            # Handle different data structures
                            score = 0
                            if isinstance(model_data, dict):
                                if model_name in model_data:
                                    score = model_data[model_name].get(metric_key, 0)
                                else:
                                    # For flattened structure (like XGBoost and Fusion)
                                    score = model_data.get(metric_key, 0)

                            if score > best_score:
                                best_score = score
                                best_model = model_name
                                best_split = str(split)

            if best_score > 0:
                results.append({
                    'Modality': modality.capitalize(),
                    'Best Model': best_model,
                    'Best Split': best_split,
                    f'Best {metric}': best_score
                })

        if results:
            df = pd.DataFrame(results)
            st.dataframe(
                df.style.background_gradient(subset=[f'Best {metric}'], cmap='Greens')
                .format({f'Best {metric}': '{:.4f}'})
            )

            # Also show as a bar chart
            fig = px.bar(
                df,
                x='Modality',
                y=f'Best {metric}',
                color='Best Model',
                title=f"Best {metric} Score by Modality",
                text=f'Best {metric}'
            )
            fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig.update_layout(yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No model performance data found.")

def show_data_explorer(data):
    """Explore the processed data"""
    st.header("Data Explorer")

    st.write("Explore the processed NHANES data used in the TriFusion-XAI system.")

    # Select modality to explore
    modality = st.selectbox("Select Modality to Explore",
                          ["Clinical", "Laboratory", "Lifestyle"],
                          key="data_modality")

    # Map to file names
    file_map = {
        "Clinical": "clinical_processed.csv",
        "Laboratory": "laboratory_processed.csv",
        "Lifestyle": "lifestyle_processed.csv"
    }

    filename = file_map[modality]
    filepath = os.path.join(DATA_DIR, filename)

    # Load data
    df = load_csv(filepath)

    if not df.empty:
        # Display basic info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", len(df))
        with col2:
            st.metric("Total Columns", len(df.columns))
        with col3:
            # Count missing values
            missing_count = df.isnull().sum().sum()
            st.metric("Missing Values", f"{missing_count:,}")
        with col4:
            # Check if target column exists
            target_cols = [col for col in df.columns if 'DIQ' in col and '010' in col]
            if target_cols:
                target_col = target_cols[0]
                positive_count = (df[target_col] == 1).sum() if df[target_col].dtype in ['int64', 'float64'] else 0
                st.metric("Positive Cases", f"{int(positive_count):,}")
            else:
                st.metric("Target Column", "Not Found")

        # Show column information
        st.subheader("Column Information")
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': [str(dtype) for dtype in df.dtypes],
            'Non-Null Count': df.notnull().count().values,
            'Null Count': df.isnull().sum().values
        })
        st.dataframe(col_info, use_container_width=True)

        # Show sample data
        st.subheader("Sample Data (First 100 rows)")
        st.dataframe(df.head(100), use_container_width=True)

        # Show basic statistics for numeric columns
        st.subheader("Statistical Summary (Numeric Columns)")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            st.dataframe(df[numeric_cols].describe(), use_container_width=True)
        else:
            st.write("No numeric columns found.")

        # Correlation matrix for numeric columns (if enough columns)
        if len(numeric_cols) > 1 and len(numeric_cols) < 20:  # Limit to avoid huge matrices
            st.subheader("Correlation Matrix")
            corr_matrix = df[numeric_cols].corr()
            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                title=f"Correlation Matrix - {modality} Features"
            )
            st.plotly_chart(fig, use_container_width=True)
        elif len(numeric_cols) >= 20:
            st.info(f"Correlation matrix skipped for {len(numeric_cols)} numeric columns (too large for display)")

    else:
        st.error(f"Could not load data from {filepath}")

    # Show target distribution if available
    st.subheader("Target Variable Distribution")
    try:
        # Load the target variable from the processed data or create it
        target_file = os.path.join(DATA_DIR, "y_processed.csv")
        if os.path.exists(target_file):
            y_data = load_csv(target_file)
            if not y_data.empty and len(y_data.columns) > 0:
                target_col = y_data.columns[0]
                # Ensure it's binary (0/1)
                y_data[target_col] = pd.to_numeric(y_data[target_col], errors='coerce').fillna(0).astype(int)

                # Count values
                value_counts = y_data[target_col].value_counts().sort_index()

                col1, col2 = st.columns([1, 1])

                with col1:
                    fig = px.pie(
                        values=value_counts.values,
                        names=['No Diabetes (0)', 'Diabetes (1)'] if len(value_counts) == 2 else value_counts.index.astype(str),
                        title="Diabetes Status Distribution",
                        color_discrete_sequence=['lightblue', 'lightcoral']
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.write("**Distribution Counts:**")
                    for val, count in value_counts.items():
                        label = "No Diabetes (0)" if val == 0 else "Diabetes (1)" if val == 1 else str(val)
                        st.write(f"- {label}: {int(count):,} ({count/len(y_data)*100:.1f}%)")
            else:
                st.info("Target variable data not available or empty.")
        else:
            # Try to extract from one of the processed files if it contains the target
            sample_file = os.path.join(DATA_DIR, "clinical_processed.csv")
            sample_df = load_csv(sample_file)
            target_cols = [col for col in sample_df.columns if 'DIQ' in col and '010' in col]
            if target_cols:
                target_col = target_cols[0]
                target_data = pd.to_numeric(sample_df[target_col], errors='coerce')
                # Convert to binary: 1.0 -> 1, everything else -> 0
                binary_target = (target_data == 1.0).astype(int)

                value_counts = binary_target.value_counts().sort_index()

                col1, col2 = st.columns([1, 1])

                with col1:
                    fig = px.pie(
                        values=value_counts.values,
                        names=['No Diabetes (0)', 'Diabetes (1)'] if len(value_counts) == 2 else value_counts.index.astype(str),
                        title="Diabetes Status Distribution (from Clinical Data)",
                        color_discrete_sequence=['lightblue', 'lightcoral']
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.write("**Distribution Counts:**")
                    for val, count in value_counts.items():
                        label = "No Diabetes (0)" if val == 0 else "Diabetes (1)" if val == 1 else str(val)
                        st.write(f"- {label}: {int(count):,} ({count/len(binary_target)*100:.1f}%)")
            else:
                st.info("Target variable (DIQ010) not found in available data files.")
    except Exception as e:
        st.error(f"Error analyzing target variable: {e}")

# Run the app
if __name__ == "__main__":
    main()