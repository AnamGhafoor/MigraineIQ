# src/config.py
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

# Model directories
MODELS_DIR = PROJECT_ROOT / "models"
ML_MODELS_DIR = MODELS_DIR / "ml"
DL_MODELS_DIR = MODELS_DIR / "dl"

# Reproducibility
RANDOM_SEED = 42

# Dataset file names (must match EXACT filenames)
SURVEY_FILE = "migraine_survey_dataset.csv"
ENV_FILE = "Medicine and Environment Impact on Migraine.csv"

# Output
MERGED_FILE = "merged.csv"
