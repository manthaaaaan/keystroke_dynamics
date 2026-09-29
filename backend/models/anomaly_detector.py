import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.ensemble import IsolationForest
from backend.feature_extraction import FEATURE_NAMES
from backend.config import THRESHOLD_AUTHENTICATED, THRESHOLD_STEP_UP_2FA

# Minimum realistic standard deviations for human biometric variability
# Prevents tight baselines from causing false rejections during normal human variance
MIN_STD_FLOORS = [
    12.0,  # dwell_mean
    5.0,   # dwell_std
    12.0,  # dwell_median
    15.0,  # dwell_min
    25.0,  # dwell_max
    18.0,  # flight_ud_mean
    10.0,  # flight_ud_std
    18.0,  # flight_ud_median
    22.0,  # flight_dd_mean
    12.0,  # flight_dd_std
    22.0,  # flight_dd_median
    1.0,   # typing_speed_cps
    0.12,  # pause_frequency
    0.10,  # backspace_ratio
    40.0,  # mouse_mean_velocity
    50.0,  # mouse_max_velocity
    20.0,  # mouse_velocity_std
    0.10,  # mouse_curvature_ratio
    20.0   # mouse_click_dwell_mean
]

class BehavioralAnomalyDetector:
    """
    Phase 3 & 4: User Behavioral Profile & Continuous Anomaly Detection
    Builds personalized baseline statistical profiles and anomaly detection models
    to monitor user sessions in real-time.
    """

    @classmethod
    def create_user_profile(cls, enrollment_feature_vectors: List[List[float]]) -> Dict[str, Any]:
        """
        Calculates mean, std, median, min, max for each biometric metric from enrollment trials.
        Also enforces minimum realistic std floors so human day-to-day variance is tolerated.
        """
        arr = np.array(enrollment_feature_vectors)
        if len(arr) == 0:
            return {}

        means = np.mean(arr, axis=0).tolist()
        raw_stds = np.std(arr, axis=0).tolist()
        
        # Apply standard deviation floors
        stds = []
        for idx, s in enumerate(raw_stds):
            floor = MIN_STD_FLOORS[idx] if idx < len(MIN_STD_FLOORS) else 1e-2
            stds.append(max(float(s), float(floor)))

        feature_stats = {}
        for idx, feat in enumerate(FEATURE_NAMES):
            feature_stats[feat] = {
                "mean": round(float(means[idx]), 3),
                "std": round(float(stds[idx]), 3),
                "min": round(float(np.min(arr[:, idx])), 3),
                "max": round(float(np.max(arr[:, idx])), 3)
            }

        return {
            "sample_count": len(arr),
            "means": means,
            "stds": stds,
            "feature_stats": feature_stats
        }

    @classmethod
    def score_sample(cls, test_vector: List[float], baseline_profile: Dict[str, Any], has_mouse: bool = True) -> Dict[str, Any]:
        """
        Compares an incoming keystroke/mouse feature vector with the enrolled user's baseline.
        Context-aware:
            - If has_mouse is False (e.g. typing password in login portal), evaluates keystroke dynamics
              without falsely penalizing the user for absent mouse movement.
            - Detects automated bot / injection attacks with superhuman (<20ms) timing.
        """
        means = np.array(baseline_profile.get("means", []))
        stds = np.array(baseline_profile.get("stds", []))
        test = np.array(test_vector)

        if len(means) == 0 or len(test) != len(means):
            return {
                "anomaly_score": 0.5,
                "trust_score": 50.0,
                "decision": "STEP_UP_2FA",
                "risk_level": "MODERATE",
                "reason": "Profile missing or dimension mismatch",
                "top_deviations": []
            }

        # 0. Bot & Replay Attack Heuristic Check
        # Human physical finger release time rarely drops below 20ms.
        dwell_mean_val = float(test[0])
        flight_ud_mean_val = float(test[5])
        if dwell_mean_val < 18.0 or flight_ud_mean_val < 15.0:
            return {
                "anomaly_score": 0.985,
                "trust_score": 1.5,
                "decision": "DENIED",
                "risk_level": "CRITICAL",
                "decision_message": "Bot / Scripted Injection Attack Detected (Superhuman Timing < 20ms). Access Blocked.",
                "top_deviations": [
                    {"feature": "dwell_mean", "z_score": 15.0, "user_mean": round(float(means[0]), 2), "actual_value": round(dwell_mean_val, 2)},
                    {"feature": "flight_ud_mean", "z_score": 12.0, "user_mean": round(float(means[5]), 2), "actual_value": round(flight_ud_mean_val, 2)}
                ]
            }

        # 1. Normalized Z-score deviation
        # Apply standard deviation floors to safeguard against zero-variance enrollment profiles
        safe_stds = np.array([
            max(float(s), MIN_STD_FLOORS[idx] if idx < len(MIN_STD_FLOORS) else 1e-2)
            for idx, s in enumerate(stds)
        ])
        z_scores = np.abs((test - means) / safe_stds)
        
        # Soft-cap z-scores
        capped_z = np.clip(z_scores, 0.0, 4.0)
        
        # 2. Adaptive Feature Weighting
        weights = np.zeros(len(test))
        # Dwell features: indices 0-4
        weights[0:5] = 1.3
        # Flight features: indices 5-10
        weights[5:11] = 1.4
        # Typing cadence & rhythm: indices 11-13
        weights[11:14] = 1.2

        if has_mouse:
            # Mouse kinematics: indices 14-18
            weights[14:19] = 1.0
        else:
            # No mouse active: zero out mouse features so login is purely cadence-driven
            weights[14:19] = 0.0

        weight_sum = np.sum(weights)
        if weight_sum > 0:
            weighted_avg_z = float(np.sum(capped_z * weights) / weight_sum)
        else:
            weighted_avg_z = 2.0

        # 3. Calibrated Sigmoid Anomaly Score
        # w_avg ~ 0.5-1.0 -> anomaly ~ 0.08-0.24 (High Trust, ACCESS GRANTED)
        # w_avg ~ 1.3-1.8 -> anomaly ~ 0.36-0.62 (STEP-UP 2FA)
        # w_avg >= 2.0   -> anomaly >= 0.73 (Impostor, ACCESS DENIED)
        anomaly_score = float(1.0 / (1.0 + np.exp(-2.2 * (weighted_avg_z - 1.55))))
        anomaly_score = round(float(np.clip(anomaly_score, 0.0, 1.0)), 4)
        trust_score = round(float((1.0 - anomaly_score) * 100.0), 1)

        # 4. Access Decision
        if anomaly_score <= THRESHOLD_AUTHENTICATED:
            decision = "GRANTED"
            risk_level = "LOW"
            decision_msg = "Biometric Cadence Verified. Access Granted."
        elif anomaly_score <= THRESHOLD_STEP_UP_2FA:
            decision = "STEP_UP_2FA"
            risk_level = "MODERATE"
            decision_msg = "Moderate Behavioral Deviation Detected. Multi-Factor Challenge Required."
        else:
            decision = "DENIED"
            risk_level = "CRITICAL"
            decision_msg = "Biometric Cadence Anomaly Exceeds Security Threshold. Access Denied (Impostor Alert)."

        # 5. Top deviated features for Explainable AI
        deviations = []
        feature_range = range(len(FEATURE_NAMES)) if has_mouse else range(14)
        for idx in feature_range:
            deviations.append({
                "feature": FEATURE_NAMES[idx],
                "z_score": round(float(z_scores[idx]), 2),
                "user_mean": round(float(means[idx]), 2),
                "actual_value": round(float(test[idx]), 2)
            })
        deviations.sort(key=lambda d: d["z_score"], reverse=True)

        return {
            "anomaly_score": anomaly_score,
            "trust_score": trust_score,
            "decision": decision,
            "risk_level": risk_level,
            "decision_message": decision_msg,
            "top_deviations": deviations[:5]
        }
