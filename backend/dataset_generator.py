import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from backend.feature_extraction import FEATURE_NAMES

def generate_benchmark_keystroke_dataset(num_users: int = 15, samples_per_user: int = 40, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Generates a realistic benchmark behavioral biometrics dataset inspired by the
    CMU Keystroke Dynamics Benchmark and Kartik Shenoy's Kaggle XGBoost challenge.
    Each user has a distinct typing signature (dwell distribution, flight dynamics, rhythm, mouse kinetics).
    """
    np.random.seed(random_state)
    records = []
    labels = []

    # Archetype profiles: (dwell_mean, dwell_std, flight_mean, flight_std, speed_cps, mouse_vel, mouse_curve)
    archetypes = [
        # 1. Fast touch typist (short dwell, tight flight, high speed, fluid mouse)
        (75.0, 12.0, 95.0, 25.0, 6.5, 450.0, 0.88),
        # 2. Methodical programmer (medium dwell, consistent flight, brisk)
        (95.0, 15.0, 140.0, 30.0, 4.8, 380.0, 0.82),
        # 3. Hunt-and-peck typist (long dwell, high flight time variance, slow speed)
        (165.0, 35.0, 320.0, 90.0, 2.3, 210.0, 0.65),
        # 4. Burst typist (very fast bursts followed by hesitations)
        (80.0, 20.0, 110.0, 60.0, 5.2, 520.0, 0.75),
        # 5. Cautious legal/clerical typist (moderate dwell, very low variance)
        (110.0, 10.0, 180.0, 22.0, 3.8, 290.0, 0.85),
        # 6. High key-rollover typist (very small or negative UD flight times)
        (90.0, 18.0, 45.0, 35.0, 5.9, 410.0, 0.79),
        # 7. Heavy-key presser (extended dwell, sharp release)
        (185.0, 25.0, 210.0, 40.0, 3.1, 330.0, 0.72),
        # 8. Jittery/erratic gamer (rapid clicks, sharp mouse turns, moderate typing)
        (85.0, 28.0, 130.0, 55.0, 4.5, 680.0, 0.58)
    ]

    for user_idx in range(num_users):
        user_name = f"user_{user_idx+1:02d}"
        arch = archetypes[user_idx % len(archetypes)]

        # Add unique user shift to avoid identical clusters
        u_dwell_mean = arch[0] + np.random.uniform(-10.0, 10.0)
        u_dwell_std = max(6.0, arch[1] + np.random.uniform(-2.0, 4.0))
        u_flight_mean = arch[2] + np.random.uniform(-20.0, 25.0)
        u_flight_std = max(10.0, arch[3] + np.random.uniform(-5.0, 8.0))
        u_speed = max(1.5, arch[4] + np.random.uniform(-0.4, 0.5))
        u_mouse_vel = arch[5] + np.random.uniform(-40.0, 40.0)
        u_mouse_curve = np.clip(arch[6] + np.random.uniform(-0.05, 0.05), 0.4, 0.95)

        for _ in range(samples_per_user):
            # Sample sample-level variations
            sample_dwell = np.random.normal(u_dwell_mean, u_dwell_std, size=20)
            sample_dwell = np.clip(sample_dwell, 30.0, 500.0)

            sample_flight_ud = np.random.normal(u_flight_mean, u_flight_std, size=19)
            sample_flight_dd = sample_flight_ud + sample_dwell[:-1]

            d_mean = float(np.mean(sample_dwell))
            d_std = float(np.std(sample_dwell))
            d_med = float(np.median(sample_dwell))
            d_min = float(np.min(sample_dwell))
            d_max = float(np.max(sample_dwell))

            f_ud_mean = float(np.mean(sample_flight_ud))
            f_ud_std = float(np.std(sample_flight_ud))
            f_ud_med = float(np.median(sample_flight_ud))

            f_dd_mean = float(np.mean(sample_flight_dd))
            f_dd_std = float(np.std(sample_flight_dd))
            f_dd_med = float(np.median(sample_flight_dd))

            speed = float(np.clip(np.random.normal(u_speed, 0.3), 1.2, 10.0))
            pause_freq = float(np.clip(np.random.beta(1.5, 8.0) * (0.4 if u_speed < 3.5 else 0.15), 0.0, 0.8))
            backspace_ratio = float(np.clip(np.random.beta(1.0, 15.0), 0.0, 0.25))

            m_vel = float(np.clip(np.random.normal(u_mouse_vel, 35.0), 50.0, 1200.0))
            m_max = float(m_vel * np.random.uniform(1.6, 2.5))
            m_std = float(m_vel * np.random.uniform(0.3, 0.6))
            curve = float(np.clip(np.random.normal(u_mouse_curve, 0.04), 0.3, 0.98))
            click_dwell = float(np.clip(np.random.normal(d_mean * 0.85, 12.0), 30.0, 250.0))

            features = [
                d_mean, d_std, d_med, d_min, d_max,
                f_ud_mean, f_ud_std, f_ud_med,
                f_dd_mean, f_dd_std, f_dd_med,
                speed, pause_freq, backspace_ratio,
                m_vel, m_max, m_std, curve, click_dwell
            ]

            records.append(features)
            labels.append(user_name)

    df_x = pd.DataFrame(records, columns=FEATURE_NAMES)
    sr_y = pd.Series(labels, name="user_id")
    return df_x, sr_y
