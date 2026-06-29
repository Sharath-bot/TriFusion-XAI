"""
Configuration file for TriFusion-XAI project.
"""

import os

# Project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Raw data subdirectories
CLINICAL_RAW_DIR = os.path.join(RAW_DATA_DIR, 'clinical')
LABORATORY_RAW_DIR = os.path.join(RAW_DATA_DIR, 'laboratory')
LIFESTYLE_RAW_DIR = os.path.join(RAW_DATA_DIR, 'lifestyle')

# Processed data files
MASTER_DATASET_PATH = os.path.join(PROCESSED_DATA_DIR, 'master_dataset.csv')
CLINICAL_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, 'clinical_data.csv')
LABORATORY_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, 'laboratory_data.csv')
LIFESTYLE_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, 'lifestyle_data.csv')

# Model directory
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# Results directory
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Notebooks directory
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, 'notebooks')

# Streamlit app directory
STREAMLIT_APP_DIR = os.path.join(PROJECT_ROOT, 'streamlit_app')

# Random seed for reproducibility
RANDOM_SEED = 42

# NHANES 2017-2020 file names (XPT format) - Updated to match your uploaded _L files
CLINICAL_FILES = ['DEMO_L.XPT', 'BMX_L.XPT', 'BPXO_L.XPT', 'BPQ_L.XPT', 'DIQ_L.XPT']
LABORATORY_FILES = ['GHB_L.XPT', 'GLU_L.XPT', 'TCHOL_L.XPT', 'HDL_L.XPT', 'TRIGLY_L.XPT']
LIFESTYLE_FILES = ['SMQ_L.XPT', 'PAQ_L.XPT', 'ALQ_L.XPT', 'SLQ_L.XPT', 'DBQ_L.XPT']
