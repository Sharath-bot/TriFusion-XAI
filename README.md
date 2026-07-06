# TriFusion-XAI: Explainable Late-Fusion Diabetes Risk Screening

TriFusion-XAI is a multimodal machine-learning project for early Type 2 Diabetes risk screening using NHANES 2017-March 2020 Pre-pandemic data. The system combines Clinical, Laboratory, and Lifestyle inputs, trains modality-specific models, fuses model probabilities with a late-fusion learner, and exposes the final workflow through a Streamlit application.

This project is a research and educational decision-support prototype. It is not a medical diagnosis tool and should not be used for clinical decisions without external validation, privacy/security review, workflow validation, monitoring, and applicable regulatory assessment.

## Current Status

The current working version is the v2 deployment workflow.

- Data preprocessing and modality construction are complete.
- Baseline split experiments are complete for 50/50, 70/30, 75/25, 80/20, and 90/10 train-test splits.
- Deployment training uses the 80/20 split with 9,537 training samples and 2,385 test samples.
- Optimized XGBoost models are saved for Clinical, Laboratory, and Lifestyle modalities.
- Late-fusion deployment model is saved and connected to the Streamlit app.
- SHAP feature-importance outputs are available for app explainability.
- The Streamlit app has a medical-friendly screening interface and model-performance review page.
- A guide-ready results document has been generated in `docs/`.

## Final Deployment Metrics

Final late-fusion model, evaluated on the deployment v2 80/20 holdout set:

| Metric | Value |
|---|---:|
| Accuracy | 0.934 |
| Precision | 0.724 |
| Recall | 0.670 |
| F1 | 0.696 |
| Specificity | 0.967 |
| Balanced Accuracy | 0.819 |
| ROC-AUC | 0.940 |
| MCC | 0.660 |

The final deployment model combines probability outputs from the Clinical, Laboratory, and Lifestyle XGBoost models using a late-fusion Logistic Regression learner.

## Project Structure

```text
TriFusion-XAI/
├── configs/
│   ├── project_config.json
│   └── selected_features.json
├── data/
│   ├── raw/                         # Original NHANES source files
│   ├── processed_v2/                # Cleaned v2 analysis datasets and reports
│   └── processed_v2_deployment/     # Deployment-ready modality datasets
├── docs/
│   └── TriFusion_XAI_Results_and_Split_Analysis.docx
├── models/
│   ├── deployment/                  # Current app models and preprocessing artifacts
│   │   ├── late_fusion/
│   │   ├── preprocessing/
│   │   └── xgboost/
│   ├── clinical/                    # Baseline split experiment models
│   ├── laboratory/
│   ├── lifestyle/
│   ├── xgboost/                     # Older optimized model artifacts
│   ├── late_fusion/                 # Older fusion artifact
│   └── preprocessing/               # Older preprocessing artifacts
├── notebooks/
│   ├── 01_Preprocessing.ipynb
│   ├── 02_Feature_Audit.ipynb
│   ├── 03_Baseline_Models.ipynb
│   ├── 04_XGBoost_Optuna.ipynb
│   ├── 05_Create_Deployment_Preprocessing.ipynb
│   ├── 05_Late_Fusion.ipynb
│   ├── 05_Model_Comparison.ipynb
│   ├── 06_SHAP_Explainability.ipynb
│   └── deployment_training/
├── results/
│   ├── baseline_v2/                 # Five-split baseline experiment outputs
│   ├── deployment_v2/               # Current deployment metrics, SHAP, test cases
│   ├── evaluation/
│   ├── late_fusion/
│   ├── shap/
│   ├── shap_explanations/
│   └── xgboost/
├── src/
│   ├── data/
│   └── deployment_training/
├── streamlit_app/
│   ├── app.py
│   ├── assets/
│   │   └── style.css
│   ├── pages/
│   │   ├── Predict_Diabetes.py
│   │   ├── Model_Performance.py
│   │   └── 03_SHAP_Explainability.py
│   └── utils/
│       ├── helpers.py
│       ├── loader.py
│       ├── predictor.py
│       └── preprocessing.py
├── tools/
│   ├── build_results_analysis_doc.py
│   └── feature_analysis.py
├── requirements.txt
├── PROGRESS_SUMMARY.txt
└── README.md
```

## Streamlit Application

Run the app from the project root:

```powershell
streamlit run streamlit_app/app.py
```

Main pages:

- `Predict_Diabetes`: clinical screening input form, modality probabilities, final risk label, ADA-style lab threshold guardrail, SHAP feature-importance tables, and model-ready scaled inputs.
- `Model_Performance`: final model metrics, optimized model comparison, explainable train-test split guide, metric guide, and raw result downloads.
- `03_SHAP_Explainability`: modality-level feature-importance review from saved v2 SHAP outputs.

## Results and Analysis Document

The current guide-ready document is:

```text
docs/TriFusion_XAI_Results_and_Split_Analysis.docx
```

It explains:

- why multiple train-test splits were tested;
- how 50/50, 70/30, 75/25, 80/20, and 90/10 behaved;
- why Laboratory models dominated the baseline split experiment;
- why 80/20 was selected for final optimized deployment;
- how the final late-fusion model compares with individual modality models;
- what questions a guide or examiner may ask.

The document is reproducible from:

```text
tools/build_results_analysis_doc.py
```

## Important Files to Keep

For the current app:

```text
streamlit_app/
src/deployment_training/
models/deployment/
data/processed_v2_deployment/
results/deployment_v2/
configs/
requirements.txt
```

For thesis, guide review, and paper evidence:

```text
notebooks/
results/baseline_v2/
results/final_model_comparison.csv
results/baseline_model_results.json
results/xgboost_results.json
results/fusion_results.json
docs/TriFusion_XAI_Results_and_Split_Analysis.docx
tools/build_results_analysis_doc.py
```

## Cleanup Candidates

These are not required for running the current Streamlit deployment app:

```text
.idea/
docs/qa_render/
CLEANUP_BACKUP_20260630_223959/
models/backup_old/
streamlit_app/app.py.backup
check_models.py
test_scaled_prediction..py
result.py
xgboost_clinical.db
xgboost_laboratory.db
xgboost_lifestyle.db
```

Do not delete `models/deployment/`, `data/processed_v2_deployment/`, or `results/deployment_v2/` if the Streamlit app should continue working.

## Verification Completed

- Python syntax checks passed for the Streamlit app pages and utility modules.
- Streamlit AppTest passed for Prediction, Model Performance, and SHAP pages.
- Real-world predictor checks passed:
  - healthy adult profile: Low risk;
  - prediabetes-range labs: Moderate display label through lab guardrail;
  - diabetes-range labs: High risk and positive screening classification.
- Local app endpoint returned HTTP 200 at `http://localhost:8501/Predict_Diabetes`.
- The Word results document was rendered through Word PDF export and visually checked page-by-page.

## License

Specify license before public release.
