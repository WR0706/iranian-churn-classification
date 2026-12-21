# -*- coding: utf-8 -*-
"""Configuration for the Iranian Churn classifier comparison."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
INNER_CV_FOLDS = 3

DATA_URL = "https://archive.ics.uci.edu/static/public/563/data.csv"
DATA_SHA256 = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
DATA_FILE = DATA_DIR / "iranian_churn.csv"

TARGET = "Churn"
DROP_COLUMNS = ["Age"]
CATEGORICAL_COLUMNS = [
    "Complains",
    "Age Group",
    "Charge Amount",
    "Tariff Plan",
    "Status",
]
NUMERIC_COLUMNS = [
    "Call Failure",
    "Subscription Length",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Customer Value",
]
FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

MODEL_NAMES = ["KNN", "NB", "DT", "LR", "SVM", "MLP", "RF"]
THRESHOLDS = [i / 100 for i in range(5, 96)]
COST_RATIOS = [(1, 1), (5, 1), (10, 1)]  # (C_FN, C_FP)

RANDOM_STATE = RANDOM_SEED

