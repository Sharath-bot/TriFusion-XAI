# TriFusion-XAI: An Explainable Late-Fusion Stacking Framework for Early Type 2 Diabetes Risk Prediction

This project aims to develop a scientifically valid multimachine learning framework for early Type 2 Diabetes prediction using the NHANES 2017–March 2020 Pre-pandemic dataset.

## Project Structure

```
TriFusion-XAI/
├── .git/                     # Git repository
├ .idea/                      # PyCharm configuration
├── .venv/                    # Python virtual environment
├── data/                     # Primary data directory
│   ├── raw/                  # Original NHANES files (organized by modality)
│   │   ├── clinical/
│   │   ├── laboratory/
│   │   └── lifestyle/
│   └── processed/            # Cleaned and merged datasets
│       ├── X_processed.csv
│       ├── y_processed.csv
│       ├── clinical_data.csv
│       ├── clinical_processed.csv
│       ├── laboratory_data.csv
│       ├── laboratory_processed.csv
│       ├── lifestyle_data.csv
│       ├── lifestyle_processed.csv
│       └── master_dataset.csv
├── models/                   # Trained models and hyperparameters
│   ├── clinical/
│   ├── laboratory/
│   ├── lifestyle/
│   ├── fusion/
│   └── xgboost/
├── notebooks/                # Jupyter notebooks for exploration and analysis
├── results/                  # Evaluation metrics, visualizations, and tables
├── src/                      # Source code
│   ├── __init__.py
│   ├── config.py             # Configuration settings
│   ├── compute_preprocess_params.py  # Script to compute preprocessing parameters
│   ├── data/                 # Data processing scripts
│   │   ├── __init__.py
│   │   ├── construct_modalities.py
│   │   ├── download_nhanes.py
│   │   ├── integrate.py
│   │   ├── integrate_data.py
│   │   ├── preprocess.py
│   │   └── split_data.py
│   ├── evaluate_models.py
│   ├── explain_with_shap.py
│   ├── preprocessing_params.pkl  # Serialized preprocessing parameters
│   ├── test.py
│   ├── train_baseline.py
│   ├── train_fusion.py
│   └── train_xgboost.py
├── streamlit_app/            # Streamlit deployment application
│   ├── app.py                # Main Streamlit application
│   └── pages/                # Streamlit pages
│       ├── __pycache__
│       └── Predict_Diabetes.py
├── xgboost_clinical.db       # Trained XGBoost clinical model
├── xgboost_laboratory.db     # Trained XGBoost laboratory model
├── xgboost_lifestyle.db      # Trained XGBoost lifestyle model
├── preprocessing_params.pkl  # Serialized preprocessing parameters (backup in src/)
├── requirements.txt          # Required Python packages
├── PROGRESS_SUMMARY.txt      # Progress tracking
├── TRAINING_SUMMARY.md       # Model training results summary
└── README.md                 # This file
```

*Note: There may be some duplicate directory structures (like TriFusion-XAI/data/) from earlier development phases that can be cleaned up later.*

## Phases

1. Data Collection
2. Data Integration
3. Data Preprocessing
4. Modality Construction
5. Baseline Model Development
6. XGBoost Optimization
7. Late-Fusion Stacking
8. Model Evaluation
9. Explainable AI (SHAP)
10. Streamlit Deployment

## Dependencies

See `requirements.txt` for required Python packages.

## Usage

Follow the phases sequentially. Each phase will generate outputs used in subsequent phases.

The Streamlit application can be run with:
```bash
streamlit run streamlit_app/app.py
```

Navigate to "Predict Diabetes Risk" in the sidebar to use the prediction interface.

## License

[Specify license]