import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path


st.set_page_config(
    page_title="Explainable AI",
    page_icon="🧠",
    layout="wide",
)

css_file = Path(__file__).parents[1] / "assets" / "style.css"
if css_file.exists():
    with css_file.open("r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parents[2]
SHAP_PATH = ROOT / "results" / "deployment_v2" / "shap"

FEATURE_NAMES = {
    "RIDAGEYR": "Age",
    "RIAGENDR": "Gender",
    "BMXHT": "Height",
    "BMXWT": "Weight",
    "BMXBMI": "BMI",
    "BMXWAIST": "Waist Circumference",
    "BPXOSY1": "Systolic BP",
    "BPXODI1": "Diastolic BP",
    "LBXGH": "HbA1c",
    "LBXGLU": "Glucose",
    "LBXTC": "Total Cholesterol",
    "LBDHDD": "HDL",
    "LBXTR": "Triglycerides",
    "LBDLDL": "LDL",
    "SMQ020": "Smoking",
    "PAQ605": "Moderate Activity",
    "PAQ620": "Vigorous Activity",
    "ALQ121": "Alcohol Frequency",
    "ALQ130": "Alcohol Drinks",
    "SLD012": "Sleep",
    "DBQ700": "Healthy Diet",
    "DBQ197": "Milk Product Consumption",
}


@st.cache_data
def load_importance(modality: str) -> pd.DataFrame:
    path = SHAP_PATH / f"{modality}_feature_importance.csv"
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)
    df = df.rename(columns={"feature": "Feature", "mean_abs_shap": "Importance"})
    df["Display Feature"] = df["Feature"].replace(FEATURE_NAMES)
    df["Modality"] = modality.title()
    return df


st.markdown(
    """
<div class="hero">
<h1>🧠 Explainable AI Dashboard</h1>
<h3>Deployment v2 SHAP Feature Importance</h3>
<p>Review the strongest Clinical, Laboratory, and Lifestyle drivers in the final XGBoost models.</p>
</div>
""",
    unsafe_allow_html=True,
)

clinical = load_importance("clinical")
laboratory = load_importance("laboratory")
lifestyle = load_importance("lifestyle")

if clinical.empty and laboratory.empty and lifestyle.empty:
    st.warning("No v2 SHAP files found. Run notebook 05_SHAP_v2 or the v2 SHAP command first.")
    st.stop()

st.subheader("Model Explainability")
c1, c2, c3 = st.columns(3)
c1.metric("Clinical Features", len(clinical))
c2.metric("Laboratory Features", len(laboratory))
c3.metric("Lifestyle Features", len(lifestyle))

st.divider()


def render_modality(df: pd.DataFrame, title: str, color_scale: str):
    st.subheader(title)
    if df.empty:
        st.warning(f"{title} SHAP file not found.")
        return

    plot_df = df.sort_values("Importance", ascending=True)
    top_feature = plot_df.iloc[-1]
    left, right = st.columns([3, 1])

    with left:
        fig = px.bar(
            plot_df,
            x="Importance",
            y="Display Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=color_scale,
            title=title,
        )
        fig.update_layout(
            height=500,
            coloraxis_showscale=False,
            yaxis_title="",
            xaxis_title="Mean |SHAP|",
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        st.metric("Most Important", top_feature["Display Feature"])
        st.metric("Importance", f"{top_feature['Importance']:.4f}")

    st.dataframe(
        df.sort_values("Importance", ascending=False),
        width="stretch",
        hide_index=True,
    )


tab1, tab2, tab3 = st.tabs(["🏥 Clinical", "🧪 Laboratory", "🏃 Lifestyle"])

with tab1:
    render_modality(clinical, "Clinical Feature Importance", "Blues")

with tab2:
    render_modality(laboratory, "Laboratory Feature Importance", "Reds")

with tab3:
    render_modality(lifestyle, "Lifestyle Feature Importance", "Greens")

st.divider()

combined = pd.concat([clinical, laboratory, lifestyle], ignore_index=True)
combined = combined.sort_values("Importance", ascending=False)

st.subheader("Top Features Across Modalities")
top = combined.head(10)
fig = px.bar(
    top.sort_values("Importance", ascending=True),
    x="Importance",
    y="Display Feature",
    color="Modality",
    orientation="h",
    title="Top 10 SHAP Features",
)
fig.update_layout(height=560, yaxis_title="", xaxis_title="Mean |SHAP|")
st.plotly_chart(fig, width="stretch")

st.subheader("Leaderboard")
leaderboard = top.copy()
leaderboard.insert(0, "Rank", range(1, len(leaderboard) + 1))
st.dataframe(leaderboard, width="stretch", hide_index=True)

st.download_button(
    "Download SHAP Summary",
    combined.to_csv(index=False),
    "deployment_v2_shap_summary.csv",
    "text/csv",
)
