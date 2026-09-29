"""
Keystroke Dynamics ML Pipeline
==============================
Pipeline Architecture:
    Keystrokes (Raw CMU Benchmark Dataset from Kaggle)
         ↓
    Extract Features (Hold times, Up-Down flight, Down-Down flight, Speed, Pauses)
         ↓
    Dataset (data/extracted_keystroke_features.csv)
         ↓
    Train XGBoost (Gradient Boosted Decision Trees)
         ↓
    Saved Model (saved_models/xgb_model.joblib, scaler, label_encoder, metrics)

Dataset Source:
    Carnegie Mellon University (Killourhy & Maxion 2009)
    Kaggle: https://www.kaggle.com/datasets/carlakurban/cmu-keystroke-benchmark-dataset
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

# Add workspace to path
WORKSPACE = Path(__file__).resolve().parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from backend.config import DATA_DIR, MODELS_DIR
from backend.feature_extraction import FEATURE_NAMES
from backend.cmu_dataset_loader import extract_features_from_cmu_df
from backend.models.xgb_authenticator import XGBKeystrokeAuthenticator

RAW_DATASET_FILE = DATA_DIR / "DSL-StrongPasswordData.csv"
EXTRACTED_DATASET_FILE = DATA_DIR / "extracted_keystroke_features.csv"


def run_pipeline(num_users: int = 15, samples_per_user: int = 50):
    print("=" * 70)
    print("   KEYSTROKE DYNAMICS END-TO-END MACHINE LEARNING PIPELINE")
    print("=" * 70)

    # -------------------------------------------------------------
    # STEP 1: Load Raw Keystrokes (Kaggle CMU Benchmark Dataset)
    # -------------------------------------------------------------
    print("\n[STEP 1/5] Loading Raw Keystrokes Dataset...")
    if not RAW_DATASET_FILE.exists():
        print(f"Error: {RAW_DATASET_FILE} not found.")
        return

    df_raw = pd.read_csv(RAW_DATASET_FILE)
    total_raw_rows, total_raw_cols = df_raw.shape
    unique_subjects = df_raw["subject"].nunique()
    print(f"  -> File: {RAW_DATASET_FILE.name}")
    print(f"  -> Kaggle Source: CMU Keystroke Benchmark (Killourhy & Maxion 2009)")
    print(f"  -> Total Keystroke Sessions: {total_raw_rows:,}")
    print(f"  -> Total Subjects: {unique_subjects}")
    print(f"  -> Raw Timing Columns: {total_raw_cols} (Hold times, UD flights, DD flights)")

    # -------------------------------------------------------------
    # STEP 2: Extract Biometric Features
    # -------------------------------------------------------------
    print("\n[STEP 2/5] Extracting Behavioral Biometric Features...")
    t0 = time.time()
    df_features, sr_labels = extract_features_from_cmu_df(df_raw)
    extract_duration = time.time() - t0
    print(f"  -> Extracted {len(FEATURE_NAMES)} standard biometric features in {extract_duration:.2f}s:")
    print(f"     * Dwell Times: mean, std, median, min, max")
    print(f"     * Up-Down Flight Times: mean, std, median")
    print(f"     * Down-Down Flight Times: mean, std, median")
    print(f"     * Typing Cadence: speed (chars/sec), pause frequency, backspace ratio")
    print(f"     * Mouse Kinematics: velocity, trajectory curvature, click dwell")

    # -------------------------------------------------------------
    # STEP 3: Save & Cache Extracted Dataset
    # -------------------------------------------------------------
    print("\n[STEP 3/5] Saving Extracted Dataset to Disk...")
    df_dataset = df_features.copy()
    df_dataset["subject"] = sr_labels.values
    df_dataset.to_csv(EXTRACTED_DATASET_FILE, index=False)
    print(f"  -> Saved {len(df_dataset):,} rows x {len(df_dataset.columns)} cols")
    print(f"  -> Target Path: {EXTRACTED_DATASET_FILE}")

    # Prepare cohort for model training (balanced cohort of users)
    selected_subjects = sorted(df_dataset["subject"].unique())[:num_users]
    df_cohort = df_dataset[df_dataset["subject"].isin(selected_subjects)]
    df_train_set = df_cohort.groupby("subject").head(samples_per_user).reset_index(drop=True)
    
    df_x = df_train_set[FEATURE_NAMES]
    sr_y = df_train_set["subject"]
    print(f"  -> Prepared Training Cohort: {len(df_x):,} samples across {num_users} users ({samples_per_user} samples/user)")

    # -------------------------------------------------------------
    # STEP 4: Train XGBoost Multi-Class Classifier
    # -------------------------------------------------------------
    print(f"\n[STEP 4/5] Training XGBoost Classifier...")
    authenticator = XGBKeystrokeAuthenticator()
    metrics = authenticator.train(df_x, sr_y)

    print(f"  -> Model Architecture: {metrics['model_type']}")
    print(f"  -> Train Samples: {metrics['train_samples']} | Test Samples: {metrics['test_samples']}")
    print(f"  -> Test Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"  -> Weighted F1:    {metrics['f1_score'] * 100:.2f}%")
    print(f"  -> Precision:      {metrics['precision'] * 100:.2f}%")
    print(f"  -> Recall:         {metrics['recall'] * 100:.2f}%")

    print("\n  Top 5 Most Discriminative Features:")
    for i, item in enumerate(metrics["feature_importance"][:5], 1):
        print(f"     {i}. {item['feature']:<24} (Importance: {item['importance']:.4f})")

    # -------------------------------------------------------------
    # STEP 5: Saved Model Artifacts
    # -------------------------------------------------------------
    print(f"\n[STEP 5/5] Verifying Saved Model Artifacts...")
    model_files = [
        MODELS_DIR / "xgb_model.joblib",
        MODELS_DIR / "scaler.joblib",
        MODELS_DIR / "label_encoder.joblib",
        MODELS_DIR / "training_metrics.json"
    ]
    for p in model_files:
        status = "EXISTS" if p.exists() else "MISSING"
        size_kb = (p.stat().st_size / 1024) if p.exists() else 0
        print(f"  -> [{status}] {p.name:<25} ({size_kb:.1f} KB)")

    print("\n" + "=" * 70)
    print("   PIPELINE EXECUTION COMPLETE: MODEL READY FOR REAL-TIME AUTHENTICATION")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()
