import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path


st.set_page_config(
    page_title="Model Performance",
    page_icon="📊",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "deployment_v2"

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "mcc",
    "balanced_accuracy",
    "roc_auc",
]

SPLIT_ORDER = ["80_20", "70_30", "60_40"]
SPLIT_NOTES = {
    "80_20": {
        "purpose": "Best fit for final model training",
        "guide": "More records are used for learning, so this split usually gives the model the strongest training base while still keeping a separate test set.",
    },
    "70_30": {
        "purpose": "Balanced validation check",
        "guide": "A larger test set checks whether the result stays stable when the evaluation sample increases.",
    },
    "60_40": {
        "purpose": "Stress test with larger holdout",
        "guide": "The model trains on fewer records and is tested on more patients, so it is a stricter robustness check.",
    },
}


def split_label(split: str) -> str:
    return str(split).replace("_", "/")


def split_sort_key(split: str) -> int:
    return SPLIT_ORDER.index(split) if split in SPLIT_ORDER else len(SPLIT_ORDER)


def prepare_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in METRIC_COLUMNS + ["test_size", "train_rows", "test_rows", "train_seconds", "best_cv_roc_auc", "n_trials"]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def metric_text(value) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.3f}"


def row_count_text(value) -> str:
    if pd.isna(value):
        return "-"
    return f"{int(value):,}"


def seconds_text(value) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.2f}s"


def readable_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in METRIC_COLUMNS + ["best_cv_roc_auc"]:
        if column in out.columns:
            out[column] = out[column].map(metric_text)
    for column in ["train_rows", "test_rows", "n_trials"]:
        if column in out.columns:
            out[column] = out[column].map(row_count_text)
    if "train_seconds" in out.columns:
        out["train_seconds"] = out["train_seconds"].map(seconds_text)
    if "test_size" in out.columns:
        out["test_size"] = out["test_size"].map(lambda value: "-" if pd.isna(value) else f"{float(value):.0%}")
    if "split" in out.columns:
        out["split"] = out["split"].map(split_label)
    return out


def rank_best(group: pd.DataFrame) -> pd.Series:
    rank_columns = [column for column in ["f1", "roc_auc", "balanced_accuracy"] if column in group.columns]
    if not rank_columns:
        return group.iloc[0]
    return group.sort_values(rank_columns, ascending=[False] * len(rank_columns)).iloc[0]


def build_split_guide(baseline_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if baseline_df.empty or "split" not in baseline_df.columns:
        return pd.DataFrame()

    for split in sorted(baseline_df["split"].dropna().unique(), key=split_sort_key):
        best = rank_best(baseline_df[baseline_df["split"] == split])
        note = SPLIT_NOTES.get(split, {"purpose": "Additional validation split", "guide": "Use this split as a supporting robustness check."})
        rows.append(
            {
                "Train/Test Split": split_label(split),
                "Training Rows": row_count_text(best.get("train_rows")),
                "Testing Rows": row_count_text(best.get("test_rows")),
                "Purpose": note["purpose"],
                "Best Baseline Model": best.get("model", "-"),
                "Best Modality": str(best.get("modality", "-")).title(),
                "F1": metric_text(best.get("f1")),
                "ROC-AUC": metric_text(best.get("roc_auc")),
                "Balanced Accuracy": metric_text(best.get("balanced_accuracy")),
                "How to Explain": note["guide"],
            }
        )
    return pd.DataFrame(rows)


def build_modality_split_table(baseline_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    required = {"split", "modality"}
    if baseline_df.empty or not required.issubset(baseline_df.columns):
        return pd.DataFrame()

    for (split, modality), group in baseline_df.groupby(["split", "modality"]):
        best = rank_best(group)
        rows.append(
            {
                "Train/Test Split": split_label(split),
                "Modality": str(modality).title(),
                "Best Model": best.get("model", "-"),
                "Accuracy": metric_text(best.get("accuracy")),
                "Recall / Sensitivity": metric_text(best.get("recall")),
                "Precision": metric_text(best.get("precision")),
                "F1": metric_text(best.get("f1")),
                "Specificity": metric_text(best.get("specificity")),
                "ROC-AUC": metric_text(best.get("roc_auc")),
                "MCC": metric_text(best.get("mcc")),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["_sort"] = out["Train/Test Split"].str.replace("/", "_").map(split_sort_key)
        out = out.sort_values(["_sort", "Modality"]).drop(columns="_sort")
    return out


def rename_for_display(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns={
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall / Sensitivity",
            "f1": "F1",
            "specificity": "Specificity",
            "mcc": "MCC",
            "balanced_accuracy": "Balanced Accuracy",
            "roc_auc": "ROC-AUC",
            "best_cv_roc_auc": "Best CV ROC-AUC",
            "modality": "Modality",
            "model": "Model",
            "split": "Train/Test Split",
            "test_size": "Test Size",
            "train_rows": "Training Rows",
            "test_rows": "Testing Rows",
            "train_seconds": "Training Time",
            "n_trials": "Optuna Trials",
        }
    )


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


baseline = prepare_numeric(load_csv(RESULTS / "baseline" / "baseline_results.csv"))
xgboost = prepare_numeric(load_csv(RESULTS / "xgboost" / "xgboost_results.csv"))
fusion = prepare_numeric(load_csv(RESULTS / "late_fusion" / "late_fusion_results.csv"))

st.title("Model Performance Review")
st.caption("Deployment-consistent v2 evaluation results for guide-ready explanation")

if baseline.empty and xgboost.empty and fusion.empty:
    st.warning("No v2 result files found. Run the deployment training workflow first.")
    st.stop()

st.divider()

st.subheader("Final Late Fusion Screening Model")

if not fusion.empty:
    row = fusion.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{row['accuracy']:.3f}")
    c2.metric("F1 Score", f"{row['f1']:.3f}")
    c3.metric("ROC AUC", f"{row['roc_auc']:.3f}")
    c4.metric("MCC", f"{row['mcc']:.3f}")

    st.caption("Final deployment model: modality probabilities from Clinical, Laboratory, and Lifestyle XGBoost models are combined by a Logistic Regression late-fusion layer.")
    fusion_display = fusion.drop(columns=["model_path"], errors="ignore")
    st.dataframe(rename_for_display(readable_table(fusion_display)), width="stretch", hide_index=True)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Train/Test Split Guide",
        "Optimized Models",
        "Detailed Baselines",
        "Downloads",
    ]
)

with tab1:
    st.subheader("Guide Table for Train/Test Splits")
    st.caption(
        "Baseline models were retrained using 80/20, 70/30, and 60/40 train/test splits. "
        "The best row for each split is selected by F1 score, with ROC-AUC and balanced accuracy shown for context."
    )

    split_guide = build_split_guide(baseline)
    if split_guide.empty:
        st.info("Split guide is not available because baseline split results were not found.")
    else:
        st.dataframe(split_guide, width="stretch", hide_index=True)

    st.subheader("Best Baseline Model by Split and Modality")
    modality_split = build_modality_split_table(baseline)
    if modality_split.empty:
        st.info("Per-modality split results are not available.")
    else:
        st.dataframe(modality_split, width="stretch", hide_index=True)

    st.subheader("Metric Explanation")
    metric_guide = pd.DataFrame(
        [
            {
                "Metric": "Recall / Sensitivity",
                "What it answers": "Of patients with diabetes in the test set, how many did the model flag?",
                "How to explain": "Important when missing a high-risk patient is costly.",
            },
            {
                "Metric": "Precision",
                "What it answers": "Of patients flagged by the model, how many were actually diabetic in the test labels?",
                "How to explain": "Higher precision means fewer false alarms.",
            },
            {
                "Metric": "F1",
                "What it answers": "How well precision and recall balance each other.",
                "How to explain": "Useful for this project because the diabetic class is smaller than the non-diabetic class.",
            },
            {
                "Metric": "ROC-AUC",
                "What it answers": "How well the model separates diabetic and non-diabetic patients across thresholds.",
                "How to explain": "Closer to 1.0 means stronger ranking ability.",
            },
            {
                "Metric": "Specificity",
                "What it answers": "Of patients without diabetes, how many did the model correctly leave unflagged?",
                "How to explain": "Useful for understanding false-positive burden.",
            },
            {
                "Metric": "MCC",
                "What it answers": "Overall correlation between predicted and true labels, considering all confusion-matrix cells.",
                "How to explain": "A stricter single score for imbalanced medical datasets.",
            },
            {
                "Metric": "Balanced Accuracy",
                "What it answers": "Average of sensitivity and specificity.",
                "How to explain": "Fairer than raw accuracy when one class is much more common.",
            },
        ]
    )
    st.dataframe(metric_guide, width="stretch", hide_index=True)

with tab2:
    st.subheader("Optimized XGBoost Models")

    if xgboost.empty:
        st.info("XGBoost v2 results are not available yet.")
    else:
        xgb_display = xgboost.drop(columns=["model_path"], errors="ignore")
        st.dataframe(rename_for_display(readable_table(xgb_display)), width="stretch", hide_index=True)
        metric = st.selectbox(
            "Optimized model chart metric",
            ["roc_auc", "f1", "accuracy", "recall", "precision", "specificity", "balanced_accuracy", "mcc"],
            index=0,
        )
        fig = px.bar(
            xgboost,
            x="modality",
            y=metric,
            color="modality",
            title=f"Optimized XGBoost {metric.replace('_', ' ').title()} by Modality",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

with tab3:
    st.subheader("Baseline Comparison")

    if baseline.empty:
        st.info("Baseline v2 results are not available yet.")
    else:
        baseline_display = baseline.drop(columns=["model_path"], errors="ignore")
        st.dataframe(rename_for_display(readable_table(baseline_display)), width="stretch", hide_index=True)

        metric = st.selectbox(
            "Baseline chart metric",
            ["roc_auc", "f1", "accuracy", "recall", "precision", "specificity", "balanced_accuracy", "mcc"],
            index=1,
        )
        fig = px.bar(
            baseline,
            x="model",
            y=metric,
            color="modality",
            facet_col="split",
            barmode="group",
            category_orders={"split": SPLIT_ORDER},
            title=f"Baseline {metric.replace('_', ' ').title()} Across Splits",
        )
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(fig, width="stretch")

with tab4:
    st.subheader("Download Raw Result Files")
    st.caption("The app tables above are formatted for explanation. These downloads preserve the raw numeric result files for audit or reuse.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.download_button(
            "Baseline Results",
            baseline.to_csv(index=False),
            "baseline_v2_results.csv",
            "text/csv",
            disabled=baseline.empty,
        )

    with col2:
        st.download_button(
            "XGBoost Results",
            xgboost.to_csv(index=False),
            "xgboost_v2_results.csv",
            "text/csv",
            disabled=xgboost.empty,
        )

    with col3:
        st.download_button(
            "Late Fusion Results",
            fusion.to_csv(index=False),
            "late_fusion_v2_results.csv",
            "text/csv",
            disabled=fusion.empty,
        )
