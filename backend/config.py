import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "saved_models"
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "keystroke_biometrics.db"

# Authentication & Anomaly Thresholds
# Anomaly Score ranges from 0.0 (exact match) to 1.0 (extreme anomaly)
THRESHOLD_AUTHENTICATED = 0.35   # Scores below this are accepted with High Trust
THRESHOLD_STEP_UP_2FA = 0.65     # Scores between 0.35 and 0.65 require 2FA challenge
# Scores > 0.65 are classified as Anomalous / Impostor

# Keystroke dynamics timing constraints (in milliseconds)
# Set MIN_DWELL_TIME_MS to 1.0ms so rapid/bot/macro keystrokes are captured and flagged
MIN_DWELL_TIME_MS = 1.0
MAX_DWELL_TIME_MS = 1000.0
MIN_FLIGHT_TIME_MS = -300.0  # Key rollover can cause negative UD flight time
MAX_FLIGHT_TIME_MS = 3000.0

DEFAULT_PORT = 8000
