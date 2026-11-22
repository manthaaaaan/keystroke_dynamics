"""
Training and Evaluation Pipeline for Siamese MLP Biometric Authenticator
========================================================================
1. Loads the CMU keystroke benchmark dataset (extracted 14-feature representations).
2. Verifies distribution, completeness, and feature validity.
3. Implements strict subject-disjoint and session-disjoint data splitting to prevent data leakage.
4. Generates balanced positive (genuine) and negative (impostor) pairs.
5. Trains Siamese MLP using Contrastive Loss with AdamW and StepLR.
6. Evaluates on:
   - Seen users (Session-disjoint test set)
   - Unseen users (Subject-disjoint zero-shot generalization test set)
7. Computes EER, ROC-AUC, FAR, FRR, Precision, Recall, F1, latency, and confusion matrix.
8. Trains baseline XGBoost on the benchmark cohort for direct empirical comparison.
9. Saves artifacts: `siamese_mlp.pt`, `siamese_scaler.joblib`, `siamese_config.json`, `siamese_metrics.json`.
"""

import time
import json
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
import xgboost as xgb

from backend.config import (
    DATA_DIR,
    MODELS_DIR,
    SIAMESE_MODEL_PATH,
    SIAMESE_SCALER_PATH,
    SIAMESE_CONFIG_PATH,
    SIAMESE_METRICS_PATH,
)
from backend.feature_extraction import FEATURE_NAMES
from backend.models.siamese_mlp import SiameseNetwork, ContrastiveLoss


# Set seeds for complete reproducibility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    """
    PyTorch Dataset for biometric verification pairs.
    """
    def __init__(self, pairs_x1: np.ndarray, pairs_x2: np.ndarray, targets: np.ndarray):
        self.x1 = torch.from_numpy(pairs_x1).float()
        self.x2 = torch.from_numpy(pairs_x2).float()
        self.y = torch.from_numpy(targets).float().unsqueeze(1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x1[idx], self.x2[idx], self.y[idx]


def generate_balanced_pairs(
    df: pd.DataFrame,
    feature_cols: List[str],
    num_pairs_per_subject: int = 400,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Generates balanced genuine (y=1) and impostor (y=0) pairs from a dataset.
    Ensures no duplicate pairs and avoids single-subject dominance.
    """
    rng = np.random.RandomState(seed)
    subjects = sorted(df["subject"].unique())
    num_subjects = len(subjects)

    subj_indices = {s: df[df["subject"] == s].index.to_numpy() for s in subjects}
    features_arr = df[feature_cols].to_numpy(dtype=np.float32)

    x1_list, x2_list, y_list = [], [], []

    # 1. Genuine pairs (same subject, different sessions)
    for s in subjects:
        idx_pool = subj_indices[s]
        n_available = len(idx_pool)
        if n_available < 2:
            continue

        pairs_seen = set()
        count = 0
        max_attempts = num_pairs_per_subject * 4
        attempts = 0

        while count < num_pairs_per_subject and attempts < max_attempts:
            attempts += 1
            i, j = rng.choice(idx_pool, size=2, replace=False)
            pair_key = (min(i, j), max(i, j))
            if pair_key not in pairs_seen:
                pairs_seen.add(pair_key)
                x1_list.append(features_arr[i])
                x2_list.append(features_arr[j])
                y_list.append(1.0)
                count += 1

    total_genuine = len(y_list)

    # 2. Impostor pairs (different subjects)
    impostor_pairs_seen = set()
    attempts = 0
    max_attempts = total_genuine * 4

    while len(impostor_pairs_seen) < total_genuine and attempts < max_attempts:
        attempts += 1
        s1, s2 = rng.choice(subjects, size=2, replace=False)
        i = rng.choice(subj_indices[s1])
        j = rng.choice(subj_indices[s2])
        pair_key = (min(i, j), max(i, j))
        if pair_key not in impostor_pairs_seen:
            impostor_pairs_seen.add(pair_key)
            x1_list.append(features_arr[i])
            x2_list.append(features_arr[j])
            y_list.append(0.0)

    # Shuffle combined dataset
    perm = rng.permutation(len(y_list))
    x1_arr = np.array(x1_list, dtype=np.float32)[perm]
    x2_arr = np.array(x2_list, dtype=np.float32)[perm]
    y_arr = np.array(y_list, dtype=np.float32)[perm]

    return x1_arr, x2_arr, y_arr, subjects


def calculate_eer_and_metrics(y_true: np.ndarray, similarity_scores: np.ndarray) -> Dict[str, Any]:
    """
    Computes biometric performance metrics:
    - ROC-AUC
    - Equal Error Rate (EER) and operating threshold
    - False Acceptance Rate (FAR) and False Rejection Rate (FRR)
    - Precision, Recall, F1-Score at EER threshold
    """
    auc = float(roc_auc_score(y_true, similarity_scores))

    # ROC curve: FPR (FAR) and TPR (1 - FRR) as threshold varies
    fpr, tpr, thresholds = roc_curve(y_true, similarity_scores, pos_label=1)
    fnr = 1.0 - tpr  # FRR

    # Find the operating point where FAR ~ FRR
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx])

    # Predictions at EER threshold
    y_pred = (similarity_scores >= eer_threshold).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    far_at_eer = float(fpr[eer_idx])
    frr_at_eer = float(fnr[eer_idx])

    # Subsample ROC curve points for compact serialization
    step = max(1, len(fpr) // 50)
    roc_curve_sampled = [
        {"fpr": round(float(fpr[i]), 5), "tpr": round(float(tpr[i]), 5), "threshold": round(float(thresholds[i]), 5)}
        for i in range(0, len(fpr), step)
    ]

    return {
        "accuracy": round(acc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
        "eer_threshold": round(eer_threshold, 4),
        "far_at_eer": round(far_at_eer, 4),
        "frr_at_eer": round(frr_at_eer, 4),
        "confusion_matrix": cm,
        "roc_curve_sampled": roc_curve_sampled,
    }


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 78)
    print("  SIAMESE MLP BEHAVIORAL BIOMETRICS: EMPIRICAL TRAINING & BENCHMARK")
    print(f"  PyTorch Backend: {device.upper()} | Python Seed: 42")
    print("=" * 78)

    # 1. Load Dataset
    csv_path = DATA_DIR / "extracted_keystroke_features.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Extracted features not found at: {csv_path}")

    df_full = pd.read_csv(csv_path)
    print(f"\n[1] Dataset Verification:")
    print(f"    Total rows: {len(df_full):,}")
    print(f"    Unique subjects: {df_full['subject'].nunique()}")
    print(f"    Missing values: {df_full.isnull().sum().sum()}")
    print(f"    Feature columns ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")

    # 2. Strict Subject-Disjoint Partition
    # Hold out 10 unseen subjects completely for Zero-Shot Generalization Test
    all_subjects = sorted(df_full["subject"].unique())
    rng = np.random.RandomState(42)
    shuffled_subjects = rng.permutation(all_subjects)

    unseen_test_subjects = sorted(shuffled_subjects[:10])   # 10 subjects (4,000 sessions)
    train_pool_subjects = sorted(shuffled_subjects[10:])   # 41 subjects (16,400 sessions)

    print(f"\n[2] Partitioning Strategy (Strict Leakage Prevention):")
    print(f"    Training/Validation Pool: {len(train_pool_subjects)} subjects (16,400 sessions)")
    print(f"    Unseen Generalization Test Set: {len(unseen_test_subjects)} subjects (4,000 sessions)")
    print(f"    Unseen Subject IDs: {unseen_test_subjects}")

    # For the 41 training subjects, apply session-disjoint split:
    # First 320 sessions per subject -> Training
    # Sessions 320..360 per subject   -> Validation
    # Sessions 360..400 per subject   -> Known-User Test
    df_pool = df_full[df_full["subject"].isin(train_pool_subjects)].copy()

    df_train_list = []
    df_val_list = []
    df_known_test_list = []

    for s in train_pool_subjects:
        sub_df = df_pool[df_pool["subject"] == s].reset_index(drop=True)
        df_train_list.append(sub_df.iloc[:320])
        df_val_list.append(sub_df.iloc[320:360])
        df_known_test_list.append(sub_df.iloc[360:])

    df_train = pd.concat(df_train_list, ignore_index=True)
    df_val = pd.concat(df_val_list, ignore_index=True)
    df_known_test = pd.concat(df_known_test_list, ignore_index=True)
    df_unseen_test = df_full[df_full["subject"].isin(unseen_test_subjects)].copy().reset_index(drop=True)

    print(f"    Split breakdown:")
    print(f"      Train set sessions:      {len(df_train):,} ({len(train_pool_subjects)} subjects x 320)")
    print(f"      Validation sessions:     {len(df_val):,} ({len(train_pool_subjects)} subjects x 40)")
    print(f"      Known-User Test sessions:{len(df_known_test):,} ({len(train_pool_subjects)} subjects x 40)")
    print(f"      Unseen-User Test sessions:{len(df_unseen_test):,} ({len(unseen_test_subjects)} subjects x 400)")

    # 3. Fit Scaler STRICTLY on Training Set
    scaler = StandardScaler()
    scaler.fit(df_train[FEATURE_NAMES].to_numpy())

    # Apply scaling
    for df_split in [df_train, df_val, df_known_test, df_unseen_test]:
        df_split[FEATURE_NAMES] = scaler.transform(df_split[FEATURE_NAMES].to_numpy())

    # 4. Generate Balanced Genuine & Impostor Pairs
    print(f"\n[3] Generating Pair Datasets (Balanced 1:1 Genuine/Impostor):")
    # Training: 350 pairs per subject x 41 subjects = ~14,350 genuine + 14,350 impostor = ~28,700 pairs
    train_x1, train_x2, train_y, _ = generate_balanced_pairs(
        df_train, FEATURE_NAMES, num_pairs_per_subject=350, seed=101
    )
    # Validation: 60 pairs per subject x 41 = ~2,460 genuine + 2,460 impostor = ~4,920 pairs
    val_x1, val_x2, val_y, _ = generate_balanced_pairs(
        df_val, FEATURE_NAMES, num_pairs_per_subject=60, seed=202
    )
    # Known-user test: 60 pairs per subject x 41 = ~4,920 pairs
    known_test_x1, known_test_x2, known_test_y, _ = generate_balanced_pairs(
        df_known_test, FEATURE_NAMES, num_pairs_per_subject=60, seed=303
    )
    # Unseen-user test: 250 pairs per subject x 10 = ~2,500 genuine + 2,500 impostor = ~5,000 pairs
    unseen_test_x1, unseen_test_x2, unseen_test_y, _ = generate_balanced_pairs(
        df_unseen_test, FEATURE_NAMES, num_pairs_per_subject=250, seed=404
    )

    print(f"    Train pairs:       {len(train_y):,} (Genuine: {int(np.sum(train_y))}, Impostor: {int(len(train_y) - np.sum(train_y))})")
    print(f"    Val pairs:         {len(val_y):,}")
    print(f"    Known-Test pairs:  {len(known_test_y):,}")
    print(f"    Unseen-Test pairs: {len(unseen_test_y):,} (Held-out subjects)")

    train_loader = DataLoader(PairDataset(train_x1, train_x2, train_y), batch_size=128, shuffle=True)
    val_loader = DataLoader(PairDataset(val_x1, val_x2, val_y), batch_size=256, shuffle=False)

    # 5. Build and Train Siamese MLP
    print(f"\n[4] Training Siamese MLP Architecture:")
    embedding_dim = 16
    margin = 1.0
    model = SiameseNetwork(input_dim=len(FEATURE_NAMES), embedding_dim=embedding_dim, dropout_rate=0.2).to(device)
    criterion = ContrastiveLoss(margin=margin)
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    epochs = 20
    best_val_loss = float("inf")
    best_model_state = None

    t0_train = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for b_x1, b_x2, b_y in train_loader:
            b_x1, b_x2, b_y = b_x1.to(device), b_x2.to(device), b_y.to(device)
            optimizer.zero_grad()
            e1, e2 = model(b_x1, b_x2)
            loss = criterion(e1, e2, b_y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(b_y)

        scheduler.step()
        avg_train_loss = total_train_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for b_x1, b_x2, b_y in val_loader:
                b_x1, b_x2, b_y = b_x1.to(device), b_x2.to(device), b_y.to(device)
                e1, e2 = model(b_x1, b_x2)
                loss = criterion(e1, e2, b_y)
                total_val_loss += loss.item() * len(b_y)

        avg_val_loss = total_val_loss / len(val_loader.dataset)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"    Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f}")

    train_time_sec = round(time.time() - t0_train, 2)
    print(f"    Training completed in: {train_time_sec}s | Best Val Loss: {best_val_loss:.5f}")

    # Load best model
    model.load_state_dict(best_model_state)
    model.eval()

    # 6. Inference Evaluation Helper
    def score_pairs(x1_arr: np.ndarray, x2_arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t_x1 = torch.from_numpy(x1_arr).float().to(device)
            t_x2 = torch.from_numpy(x2_arr).float().to(device)
            e1 = model.get_embedding(t_x1)
            e2 = model.get_embedding(t_x2)
            cos = torch.sum(e1 * e2, dim=1).clamp(-1.0, 1.0)
            sim = (cos + 1.0) / 2.0
            return sim.cpu().numpy()

    # Measure inference latency over 1,000 pair evaluations
    t0_lat = time.perf_counter()
    _ = score_pairs(known_test_x1[:1000], known_test_x2[:1000])
    latency_per_pair_ms = round(((time.perf_counter() - t0_lat) / 1000.0) * 1000.0, 3)

    # 7. Evaluate on Known Users and Unseen Users
    print(f"\n[5] Empirical Evaluation of Siamese MLP:")
    known_sims = score_pairs(known_test_x1, known_test_x2)
    known_metrics = calculate_eer_and_metrics(known_test_y, known_sims)

    unseen_sims = score_pairs(unseen_test_x1, unseen_test_x2)
    unseen_metrics = calculate_eer_and_metrics(unseen_test_y, unseen_sims)

    print(f"    A. Seen Users Test Set (Sessions 360-400 of 41 training subjects):")
    print(f"       Accuracy:  {known_metrics['accuracy'] * 100:.2f}%")
    print(f"       ROC-AUC:   {known_metrics['roc_auc']:.4f}")
    print(f"       EER:       {known_metrics['eer'] * 100:.2f}% (Threshold: {known_metrics['eer_threshold']:.4f})")
    print(f"       FAR:       {known_metrics['far_at_eer'] * 100:.2f}% | FRR: {known_metrics['frr_at_eer'] * 100:.2f}%")
    print(f"       Precision: {known_metrics['precision']:.4f} | Recall: {known_metrics['recall']:.4f} | F1: {known_metrics['f1_score']:.4f}")

    print(f"    B. Unseen Users Generalization Test (10 completely held-out subjects):")
    print(f"       Accuracy:  {unseen_metrics['accuracy'] * 100:.2f}%")
    print(f"       ROC-AUC:   {unseen_metrics['roc_auc']:.4f}")
    print(f"       EER:       {unseen_metrics['eer'] * 100:.2f}% (Threshold: {unseen_metrics['eer_threshold']:.4f})")
    print(f"       FAR:       {unseen_metrics['far_at_eer'] * 100:.2f}% | FRR: {unseen_metrics['frr_at_eer'] * 100:.2f}%")
    print(f"       Precision: {unseen_metrics['precision']:.4f} | Recall: {unseen_metrics['recall']:.4f} | F1: {unseen_metrics['f1_score']:.4f}")

    # 8. Train & Evaluate Baseline XGBoost on Multi-Class Classification for Comparison
    print(f"\n[6] Baseline XGBoost Multi-Class Evaluation on Known Test Set:")
    t0_xgb = time.time()
    # Train multi-class XGBoost on df_train
    xgb_clf = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="mlogloss",
        random_state=42
    )
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_train_lbl = le.fit_transform(df_train["subject"].values)
    y_test_lbl = le.transform(df_known_test["subject"].values)

    xgb_clf.fit(df_train[FEATURE_NAMES].values, y_train_lbl)
    xgb_train_time = round(time.time() - t0_xgb, 2)

    # Test multi-class predictions
    y_pred_xgb = xgb_clf.predict(df_known_test[FEATURE_NAMES].values)
    xgb_acc = float(accuracy_score(y_test_lbl, y_pred_xgb))
    xgb_prec, xgb_rec, xgb_f1, _ = precision_recall_fscore_support(
        y_test_lbl, y_pred_xgb, average="weighted", zero_division=0
    )

    t0_xgb_lat = time.perf_counter()
    _ = xgb_clf.predict_proba(df_known_test[FEATURE_NAMES].values[:1000])
    xgb_latency_per_sample_ms = round(((time.perf_counter() - t0_xgb_lat) / 1000.0) * 1000.0, 3)

    print(f"    XGBoost Multi-Class Accuracy: {xgb_acc * 100:.2f}% ({len(train_pool_subjects)} classes)")
    print(f"    XGBoost Weighted F1:         {xgb_f1:.4f}")
    print(f"    XGBoost Training Time:       {xgb_train_time}s")
    print(f"    XGBoost Inference Latency:   {xgb_latency_per_sample_ms}ms/sample")
    print(f"    * Note: Multi-class XGBoost CANNOT generalize to unseen subjects without complete retraining.")
    print(f"            Siamese MLP evaluates zero-shot biometric verification out of the box.")

    # 9. Save Artifacts
    print(f"\n[7] Serializing Artifacts to {MODELS_DIR}:")
    MODELS_DIR.mkdir(exist_ok=True)

    # Save PyTorch weights
    torch.save(best_model_state, SIAMESE_MODEL_PATH)
    print(f"    Saved model weights:   {SIAMESE_MODEL_PATH.name}")

    # Save fitted scaler
    joblib.dump(scaler, SIAMESE_SCALER_PATH)
    print(f"    Saved standard scaler: {SIAMESE_SCALER_PATH.name}")

    # Save model config
    config_data = {
        "architecture": "Siamese MLP (Twin Embedding Tower)",
        "input_dim": len(FEATURE_NAMES),
        "embedding_dim": embedding_dim,
        "layers": [64, 32, 16],
        "dropout_rate": 0.2,
        "normalization": "L2 unit hypersphere",
        "loss_function": "Contrastive Loss",
        "margin": margin,
        "decision_threshold_similarity": known_metrics["eer_threshold"],
        "eer": known_metrics["eer"],
        "unseen_eer": unseen_metrics["eer"],
    }
    with open(SIAMESE_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)
    print(f"    Saved config:          {SIAMESE_CONFIG_PATH.name}")

    # Save comprehensive metrics json
    final_metrics = {
        "model_type": "Siamese MLP (Deep Metric Learning)",
        "framework": "PyTorch",
        "training_time_seconds": train_time_sec,
        "inference_latency_ms": latency_per_pair_ms,
        "epochs": epochs,
        "batch_size": 128,
        "train_pairs": len(train_y),
        "val_pairs": len(val_y),
        "known_test_metrics": known_metrics,
        "unseen_generalization_metrics": unseen_metrics,
        "xgboost_comparison": {
            "accuracy": round(xgb_acc, 4),
            "precision": round(float(xgb_prec), 4),
            "recall": round(float(xgb_rec), 4),
            "f1_score": round(float(xgb_f1), 4),
            "training_time_seconds": xgb_train_time,
            "inference_latency_ms": xgb_latency_per_sample_ms,
            "can_generalize_to_unseen_users": False,
        },
    }
    with open(SIAMESE_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"    Saved metrics:         {SIAMESE_METRICS_PATH.name}")

    print("\n" + "=" * 78)
    print("  TRAINING & BENCHMARK COMPLETED SUCCESSFULLY.")
    print("=" * 78)


if __name__ == "__main__":
    main()
