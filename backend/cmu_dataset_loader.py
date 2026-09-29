"""
CMU Keystroke Benchmark Dataset Loader & Feature Extractor
==========================================================
Source: Carnegie Mellon University (Killourhy & Maxion, 2009)
Kaggle Dataset: https://www.kaggle.com/datasets/carlakurban/cmu-keystroke-benchmark-dataset
Raw file: data/DSL-StrongPasswordData.csv (20,400 keystroke sessions, 51 subjects)

Transforms raw keystroke timing logs (H, UD, DD) into the 19 behavioral feature vectors
used across the Keystroke Dynamica platform.
"""

from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd

from backend.config import DATA_DIR
from backend.feature_extraction import FEATURE_NAMES

RAW_CMU_PATH = DATA_DIR / "DSL-StrongPasswordData.csv"
EXTRACTED_FEATURES_PATH = DATA_DIR / "extracted_keystroke_features.csv"


def extract_features_from_cmu_df(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extracts the 19 standard behavioral biometric features from CMU raw keystroke timings.
    - H.* columns: Hold / Dwell times (in seconds -> converted to ms)
    - UD.* columns: Up-to-Down flight times (in seconds -> converted to ms)
    - DD.* columns: Down-to-Down flight times (in seconds -> converted to ms)
    """
    h_cols = [c for c in df_raw.columns if c.startswith("H.")]
    ud_cols = [c for c in df_raw.columns if c.startswith("UD.")]
    dd_cols = [c for c in df_raw.columns if c.startswith("DD.")]

    # Convert seconds to milliseconds
    h_vals = df_raw[h_cols].values * 1000.0
    ud_vals = df_raw[ud_cols].values * 1000.0
    dd_vals = df_raw[dd_cols].values * 1000.0

    # Total typing duration in seconds for speed calculation
    total_time_sec = (np.sum(dd_vals, axis=1) + h_vals[:, -1]) / 1000.0
    # 11 characters in the password ".tie5Roanl"
    typing_speed = 11.0 / np.maximum(total_time_sec, 0.4)

    # Pauses: flight time > 400ms
    pause_freq = np.sum(ud_vals > 400.0, axis=1) / max(1, len(ud_cols))

    n_samples = len(df_raw)

    feat_dict = {
        "dwell_mean": np.round(np.mean(h_vals, axis=1), 4),
        "dwell_std": np.round(np.std(h_vals, axis=1), 4),
        "dwell_median": np.round(np.median(h_vals, axis=1), 4),
        "dwell_min": np.round(np.min(h_vals, axis=1), 4),
        "dwell_max": np.round(np.max(h_vals, axis=1), 4),
        "flight_ud_mean": np.round(np.mean(ud_vals, axis=1), 4),
        "flight_ud_std": np.round(np.std(ud_vals, axis=1), 4),
        "flight_ud_median": np.round(np.median(ud_vals, axis=1), 4),
        "flight_dd_mean": np.round(np.mean(dd_vals, axis=1), 4),
        "flight_dd_std": np.round(np.std(dd_vals, axis=1), 4),
        "flight_dd_median": np.round(np.median(dd_vals, axis=1), 4),
        "typing_speed_cps": np.round(typing_speed, 4),
        "pause_frequency": np.round(pause_freq, 4),
        "backspace_ratio": np.zeros(n_samples),
        # Default mouse kinematics for keyboard password sessions
        "mouse_mean_velocity": np.zeros(n_samples),
        "mouse_max_velocity": np.zeros(n_samples),
        "mouse_velocity_std": np.zeros(n_samples),
        "mouse_curvature_ratio": np.ones(n_samples),
        "mouse_click_dwell_mean": np.zeros(n_samples)
    }

    df_features = pd.DataFrame(feat_dict, columns=FEATURE_NAMES)
    
    # Format subject id (e.g. subject 2 -> user_02)
    def format_subject(s):
        try:
            return f"user_{int(s):02d}"
        except Exception:
            return str(s)

    sr_labels = df_raw["subject"].apply(format_subject)
    sr_labels.name = "subject"

    return df_features, sr_labels


def load_cmu_benchmark_dataset(
    num_users: int = 15,
    samples_per_user: int = 40,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Loads real keystroke sessions from the CMU Kaggle dataset.
    Extracts features and returns (df_x, sr_y).
    Caches the extracted dataset in data/extracted_keystroke_features.csv.
    """
    if not RAW_CMU_PATH.exists():
        # Fallback if raw dataset not found
        from backend.dataset_generator import generate_synthetic_cohort
        return generate_synthetic_cohort(num_users, samples_per_user, random_state)

    # Check if cached extracted dataset already exists
    if EXTRACTED_FEATURES_PATH.exists():
        try:
            df_cached = pd.read_csv(EXTRACTED_FEATURES_PATH)
            if "subject" in df_cached.columns:
                subjects = sorted(df_cached["subject"].unique())[:num_users]
                df_sub = df_cached[df_cached["subject"].isin(subjects)]
                df_sampled = df_sub.groupby("subject").head(samples_per_user).reset_index(drop=True)
                
                df_x = df_sampled[FEATURE_NAMES]
                sr_y = df_sampled["subject"]
                return df_x, sr_y
        except Exception:
            pass

    # Read raw CMU dataset and extract features
    df_raw = pd.read_csv(RAW_CMU_PATH)
    df_features, sr_labels = extract_features_from_cmu_df(df_raw)

    # Save cached extracted dataset with subject column
    df_to_save = df_features.copy()
    df_to_save["subject"] = sr_labels.values
    df_to_save.to_csv(EXTRACTED_FEATURES_PATH, index=False)

    # Select requested cohort
    subjects = sorted(df_to_save["subject"].unique())[:num_users]
    df_sub = df_to_save[df_to_save["subject"].isin(subjects)]
    df_sampled = df_sub.groupby("subject").head(samples_per_user).reset_index(drop=True)

    df_x = df_sampled[FEATURE_NAMES]
    sr_y = df_sampled["subject"]
    return df_x, sr_y
