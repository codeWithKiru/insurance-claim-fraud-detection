
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "fraud_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

# Reproducibility
RANDOM_STATE = 42

# Dataset splitting
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.25  # 25% of the remaining 80% = 20% overall

# Cross-validation
CV_FOLDS = 5
SCORING_METRIC = "average_precision"

# Fraud detection cost settings
FALSE_NEGATIVE_COST = 20
FALSE_POSITIVE_COST = 1
