# TriFusion-XAI: An Explainable Late-Fusion Stacking Framework for Early Type 2 Diabetes Risk Prediction

This project aims to develop a scientifically valid multimachine learning framework for early Type 2 Diabetes prediction using the NHANES 2017–March 2020 Pre-pandemic dataset.

## Project Structure

- `data/`: Contains raw and processed data
  - `raw/`: Original NHANES files (organized by modality)
  - `processed/`: Cleaned and merged datasets
- `models/`: Trained models and hyperparameters
- `notebooks/`: Jupyter notebooks for exploration and analysis
- `src/`: Source code
  - `data/`: Data processing scripts
- `results/`: Evaluation metrics, visualizations, and tables
- `streamlit_app/`: Streamlit deployment application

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

## License

[Specify license]
