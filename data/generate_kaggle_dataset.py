"""
Kaggle-Style Dataset Generator: Keystroke Dynamics Biometric Authentication
============================================================================
Generates a binary classification dataset (target: 0 or 1) modeled on the
CMU Keystroke Dynamics Benchmark (Killourhy & Maxion 2009) + Kartik Shenoy's
Kaggle XGB challenge.

Each row is one typing session.
Target:
  1 = genuine user (session belongs to the claimed user)
  0 = impostor (session belongs to a different typist)

Features: 30 features including:
  - Keystroke dwell times (H.key) — mean, std, median, min, max, q25, q75, IQR
  - Up-to-Down flight times (UD.key) — mean, std, median, min, max
  - Down-to-Down flight times (DD.key) — mean, std, median, min, max
  - Typing cadence — chars per second, pause frequency, backspace ratio, burst length
  - Mouse kinematics — mean velocity, max velocity, velocity std, curvature ratio,
                       click dwell mean, click dwell std, total distance traveled
"""

import numpy as np
import pandas as pd
import itertools

np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# Subject Archetypes: each tuple is
# (dwell_mean, dwell_std, flight_mean, flight_std, speed_cps,
#  mouse_vel, mouse_curve, burst_len)
# ─────────────────────────────────────────────────────────────────────────────
ARCHETYPES = [
    (72.0,  11.0,  90.0,  22.0,  6.8,  470.0, 0.89, 5.5),   # A1: fast touch-typist
    (95.0,  15.0, 140.0,  28.0,  5.0,  385.0, 0.82, 4.2),   # A2: methodical programmer
    (168.0, 36.0, 325.0,  92.0,  2.2,  215.0, 0.64, 2.1),   # A3: hunt-and-peck
    (82.0,  21.0, 108.0,  62.0,  5.4,  540.0, 0.74, 6.8),   # A4: burst typist
    (112.0, 10.0, 178.0,  21.0,  3.9,  295.0, 0.86, 3.3),   # A5: cautious clerical
    (90.0,  17.0,  44.0,  34.0,  6.1,  415.0, 0.78, 5.1),   # A6: high key-rollover
    (188.0, 24.0, 215.0,  42.0,  3.0,  335.0, 0.71, 2.8),   # A7: heavy presser
    (87.0,  27.0, 132.0,  57.0,  4.6,  690.0, 0.57, 4.9),   # A8: gamer-erratic
    (105.0, 19.0, 155.0,  35.0,  4.2,  360.0, 0.80, 3.8),   # A9: moderate steady
    (130.0, 22.0, 200.0,  50.0,  3.5,  280.0, 0.75, 3.0),   # A10: deliberate
]

NUM_SUBJECTS       = 51    # genuine users in the dataset
GENUINE_SAMPLES    = 50    # genuine sessions per subject
IMPOSTOR_RATIO     = 1.0   # impostors : genuine ratio (1:1 balanced)
IMPOSTOR_SAMPLES   = int(GENUINE_SAMPLES * IMPOSTOR_RATIO)


def make_user_profile(arch_idx: int, rng: np.random.Generator):
    arch = ARCHETYPES[arch_idx % len(ARCHETYPES)]
    return {
        "dwell_mean": arch[0] + rng.uniform(-12, 12),
        "dwell_std":  max(6.0, arch[1] + rng.uniform(-2, 5)),
        "flight_mean": arch[2] + rng.uniform(-25, 30),
        "flight_std":  max(10.0, arch[3] + rng.uniform(-5, 10)),
        "speed": max(1.5, arch[4] + rng.uniform(-0.5, 0.6)),
        "mouse_vel": arch[5] + rng.uniform(-50, 50),
        "mouse_curve": float(np.clip(arch[6] + rng.uniform(-0.06, 0.06), 0.35, 0.97)),
        "burst_len": max(2.0, arch[7] + rng.uniform(-1, 1.5)),
    }


def sample_session(profile: dict, rng: np.random.Generator, n_keys: int = 45) -> dict:
    dm, ds = profile["dwell_mean"], profile["dwell_std"]
    fm, fs = profile["flight_mean"], profile["flight_std"]
    spd    = profile["speed"]
    mv     = profile["mouse_vel"]
    mc     = profile["mouse_curve"]
    bl     = profile["burst_len"]

    dwell  = rng.normal(dm, ds, n_keys).clip(20, 700)
    fud    = rng.normal(fm, fs, n_keys - 1).clip(-250, 2500)
    fdd    = (dwell[:-1] + fud).clip(25, 3000)

    d_mean   = float(np.mean(dwell))
    d_std    = float(np.std(dwell))
    d_med    = float(np.median(dwell))
    d_min    = float(np.min(dwell))
    d_max    = float(np.max(dwell))
    d_q25    = float(np.percentile(dwell, 25))
    d_q75    = float(np.percentile(dwell, 75))
    d_iqr    = d_q75 - d_q25

    ud_mean  = float(np.mean(fud))
    ud_std   = float(np.std(fud))
    ud_med   = float(np.median(fud))
    ud_min   = float(np.min(fud))
    ud_max   = float(np.max(fud))

    dd_mean  = float(np.mean(fdd))
    dd_std   = float(np.std(fdd))
    dd_med   = float(np.median(fdd))
    dd_min   = float(np.min(fdd))
    dd_max   = float(np.max(fdd))

    actual_speed = float(np.clip(rng.normal(spd, 0.35), 1.2, 12.0))
    # pauses > 400ms
    pause_freq   = float(np.clip(rng.beta(1.5, 8.0) * (0.4 if spd < 3.5 else 0.15), 0.0, 0.8))
    backspace_rt = float(np.clip(rng.beta(1.0, 15.0), 0.0, 0.30))
    burst_mean   = float(np.clip(rng.normal(bl, 0.8), 1.5, 12.0))

    m_vel   = float(np.clip(rng.normal(mv, 40.0), 50.0, 1500.0))
    m_max   = float(m_vel * rng.uniform(1.5, 2.8))
    m_std   = float(m_vel * rng.uniform(0.25, 0.65))
    curve   = float(np.clip(rng.normal(mc, 0.045), 0.25, 0.98))
    # click dwell correlates loosely with key dwell
    click_d_mean = float(np.clip(rng.normal(d_mean * 0.88, 14.0), 25.0, 350.0))
    click_d_std  = float(np.clip(rng.normal(d_std  * 0.60,  8.0),  5.0, 120.0))
    # total mouse path distance (pixels)
    total_dist   = float(np.clip(rng.normal(850.0, 180.0), 200.0, 3000.0))

    return {
        # ── Dwell times ────────────────────────────────────────
        "H_mean":       round(d_mean, 4),
        "H_std":        round(d_std,  4),
        "H_median":     round(d_med,  4),
        "H_min":        round(d_min,  4),
        "H_max":        round(d_max,  4),
        "H_q25":        round(d_q25,  4),
        "H_q75":        round(d_q75,  4),
        "H_IQR":        round(d_iqr,  4),
        # ── Up-to-Down flight times ────────────────────────────
        "UD_mean":      round(ud_mean, 4),
        "UD_std":       round(ud_std,  4),
        "UD_median":    round(ud_med,  4),
        "UD_min":       round(ud_min,  4),
        "UD_max":       round(ud_max,  4),
        # ── Down-to-Down flight times ──────────────────────────
        "DD_mean":      round(dd_mean, 4),
        "DD_std":       round(dd_std,  4),
        "DD_median":    round(dd_med,  4),
        "DD_min":       round(dd_min,  4),
        "DD_max":       round(dd_max,  4),
        # ── Typing rhythm & cadence ────────────────────────────
        "typing_speed_cps": round(actual_speed,  4),
        "pause_frequency":  round(pause_freq,    4),
        "backspace_ratio":  round(backspace_rt,  4),
        "burst_length_mean": round(burst_mean,   4),
        # ── Mouse kinematics ───────────────────────────────────
        "mouse_mean_velocity":  round(m_vel,        4),
        "mouse_max_velocity":   round(m_max,        4),
        "mouse_velocity_std":   round(m_std,        4),
        "mouse_curvature_ratio": round(curve,       4),
        "mouse_click_dwell_mean": round(click_d_mean, 4),
        "mouse_click_dwell_std":  round(click_d_std,  4),
        "mouse_total_distance":   round(total_dist,   4),
    }


def main():
    rng = np.random.default_rng(42)
    records = []

    # Build user profiles
    profiles = {}
    for uid in range(1, NUM_SUBJECTS + 1):
        profiles[uid] = make_user_profile(uid - 1, rng)

    print(f"Generating dataset for {NUM_SUBJECTS} subjects...")
    print(f"  {GENUINE_SAMPLES} genuine sessions each  -> {NUM_SUBJECTS * GENUINE_SAMPLES:,} genuine rows")
    print(f"  {IMPOSTOR_SAMPLES} impostor sessions each -> {NUM_SUBJECTS * IMPOSTOR_SAMPLES:,} impostor rows")

    for uid in range(1, NUM_SUBJECTS + 1):
        subject_id = f"subject_{uid:03d}"
        p = profiles[uid]

        # ── Genuine sessions ────────────────────────────────
        for _ in range(GENUINE_SAMPLES):
            row = sample_session(p, rng)
            row["subject_id"] = subject_id
            row["target"] = 1          # genuine
            records.append(row)

        # ── Impostor sessions ───────────────────────────────
        # Randomly pick other subjects as impostors
        impostor_ids = [i for i in range(1, NUM_SUBJECTS + 1) if i != uid]
        chosen = rng.choice(impostor_ids, size=IMPOSTOR_SAMPLES, replace=True)
        for imp_uid in chosen:
            row = sample_session(profiles[imp_uid], rng)
            row["subject_id"] = subject_id  # session claims to be the genuine user
            row["target"] = 0               # but it's an impostor
            records.append(row)

    df = pd.DataFrame(records)

    # Reorder columns: features first, then subject_id and target
    feature_cols = [c for c in df.columns if c not in ("subject_id", "target")]
    df = df[feature_cols + ["subject_id", "target"]]

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    out_path = "data/keystroke_dynamics_kaggle.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df):,} rows x {len(df.columns)} columns -> {out_path}")
    print(f"  Target distribution: 1 (genuine)={df['target'].sum():,}  |  0 (impostor)={(df['target']==0).sum():,}")
    print(f"  Subjects: {df['subject_id'].nunique()}")
    print(f"\nColumn names ({len(feature_cols)} features + subject_id + target):")
    for c in df.columns:
        print(f"  {c}")


if __name__ == "__main__":
    main()
