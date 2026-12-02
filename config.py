"""
StudyHive configuration.

Edit the values here to change dataset size, model options
and app behaviour. Everything else reads from this file.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHART_DIR = os.path.join(BASE_DIR, "static", "charts")
DB_PATH = os.path.join(BASE_DIR, "studyhive.db")

TRAIN_FILE = os.path.join(DATA_DIR, "train-00000-of-00001.parquet")
VALIDATION_FILE = os.path.join(DATA_DIR, "validation-00000-of-00001.parquet")

# ------------------------------------------------------------
# Training sizes (pairs). Larger = more accurate but slower.
# ------------------------------------------------------------
TRAIN_PAIRS = 150000         # pairs used to train the hybrid classifier
DEV_PAIRS = 10000            # held-out pairs from train split, for threshold tuning
TEST_PAIRS = 10000           # pairs from the official validation split, for final results
ENCODER_SENTENCES = 200000   # questions used to fit TF-IDF / LSA vocabularies
RANDOM_SEED = 42

# ------------------------------------------------------------
# Semantic encoders
# ------------------------------------------------------------
LSA_COMPONENTS = 200

# Sentence-BERT is used automatically when the
# sentence-transformers package is installed.
# Set USE_SBERT = False to force the lightweight mode.
USE_SBERT = True
SBERT_MODEL = "all-MiniLM-L6-v2"

# ------------------------------------------------------------
# Forum
# ------------------------------------------------------------
SEED_QUESTIONS = 3000        # student-related questions loaded into the forum
CANDIDATES = 30
# Probability needed for the red "likely duplicate" alert. Stricter than the
# F1-optimal threshold, because false alarms annoy students; matches between
# the F1 threshold and this value are shown as "similar".
ALERT_THRESHOLD = 0.60              # questions retrieved before re-ranking
RELATED_SHOWN = 5            # related questions shown to the user
SECRET_KEY = "studyhive-bia3243"
