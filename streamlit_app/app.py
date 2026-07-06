import streamlit as st
from pathlib import Path

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="TriFusion-XAI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Load CSS
# --------------------------------------------------

css_file = Path(__file__).parent / "assets" / "style.css"

if css_file.exists():
    with open(css_file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.image(
        "https://img.icons8.com/fluency/96/artificial-intelligence.png",
        width=80
    )

    st.title("TriFusion-XAI")

    st.caption(
        "Explainable Diabetes Screening Support"
    )

    st.divider()

    st.success("✓ Clinical model")

    st.success("✓ Laboratory model")

    st.success("✓ Lifestyle model")

    st.success("✓ Late Fusion")

    st.success("✓ Explainable AI")

    st.divider()

    st.info(
        """
Navigation

• 🩺 Diabetes Screening

• 📊 Performance Review

• 🔍 SHAP Explainability

• ℹ About
"""
    )

# --------------------------------------------------
# Hero
# --------------------------------------------------

st.markdown(
"""
<div class="hero">

<h1>🩺 TriFusion-XAI</h1>

<h3>
Clinical decision-support research prototype
for early Type 2 Diabetes risk screening
</h3>

</div>
""",
unsafe_allow_html=True
)

# --------------------------------------------------
# Cards
# --------------------------------------------------

col1,col2,col3=st.columns(3)

with col1:

    st.markdown(
    """
<div class="card">

<h2>🏥 Clinical</h2>

<p>Anthropometric & Vital Signs</p>

<h1>8</h1>

Features

</div>
""",
unsafe_allow_html=True
)

with col2:

    st.markdown(
"""
<div class="card">

<h2>🧪 Laboratory</h2>

<p>Biochemical Parameters</p>

<h1>6</h1>

Features

</div>
""",
unsafe_allow_html=True
)

with col3:

    st.markdown(
"""
<div class="card">

<h2>🏃 Lifestyle</h2>

<p>Behavioral Risk Factors</p>

<h1>8</h1>

Features

</div>
""",
unsafe_allow_html=True
)

st.write("")

# --------------------------------------------------
# Architecture
# --------------------------------------------------

st.header("Framework")

st.markdown("""

```text
Clinical Data
      │
      ▼
Clinical XGBoost

Laboratory Data
      │
      ▼
Laboratory XGBoost

Lifestyle Data
      │
      ▼
Lifestyle XGBoost

      │
      ▼

Late Fusion
(Logistic Regression)

      │
      ▼

Final Screening Risk

      │
      ▼

SHAP Explainability
  """)

st.divider()

st.subheader("Highlights")
c1,c2,c3,c4=st.columns(4)

c1.metric(
"Clinical Model",
"XGBoost"
)

c2.metric(
"Fusion",
"Late"
)

c3.metric(
"Explainability",
"SHAP"
)

c4.metric(
"Deployment",
"Streamlit"
)

st.divider()

st.subheader("Project Overview")

st.write("""

TriFusion-XAI integrates three complementary patient information groups:

• Clinical Information

• Laboratory Biomarkers

• Lifestyle Factors

using optimized XGBoost classifiers.

The probability outputs are fused using a Logistic Regression meta-learner to support an interpretable screening assessment.

""")

st.info(
"Open Diabetes Screening from the sidebar to start an assessment."
)

st.divider()

st.caption(
"© 2026 TriFusion-XAI • Explainable screening support for healthcare research"
)
