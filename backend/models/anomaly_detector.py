import numpy as np
from typing import Dict, Any, List, Optional
from backend.feature_extraction import FEATURE_NAMES
from backend.config import THRESHOLD_AUTHENTICATED, THRESHOLD_STEP_UP_2FA

# Minimum realistic standard deviations for human biometric variability (14 keystroke features)
# Prevents tight baselines from causing false rejections during normal human day-to-day variance
MIN_STD_FLOORS = [
    12.0,  # dwell_mean
    6.0,   # dwell_std
    12.0,  # dwell_median
    15.0,  # dwell_min
    30.0,  # dwell_max
    20.0,  # flight_ud_mean
    12.0,  # flight_ud_std
    20.0,  # flight_ud_median
    25.0,  # flight_dd_mean
    15.0,  # flight_dd_std
    25.0,  # flight_dd_median
    1.0,   # typing_speed_cps
    0.15,  # pause_frequency
    0.10   # backspace_ratio
]

class BehavioralAnomalyDetector:
    """
    Phase 3 & 4: User Behavioral Profile & Continuous Anomaly Detection
    Pure Keystroke Dynamics: Builds personalized baseline statistical profiles
    and anomaly detection scoring to monitor typing cadence in real-time.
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
    def score_sample(cls, test_vector: List[float], baseline_profile: Dict[str, Any], has_mouse: bool = False) -> Dict[str, Any]:
        """
        Compares an incoming keystroke feature vector with the enrolled user's baseline.
        Evaluates pure keystroke rhythm, key hold durations, and flight transitions.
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
        # Human physical finger release time rarely drops below 18ms.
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

        # 1. Normalized Z-score deviation with calibrated floors
        safe_stds = np.array([
            max(float(s), MIN_STD_FLOORS[idx] if idx < len(MIN_STD_FLOORS) else 1e-2)
            for idx, s in enumerate(stds)
        ])
        z_scores = np.abs((test - means) / safe_stds)

        # Soft-cap z-scores at 4.0 to prevent single outliers from dominating
        capped_z = np.clip(z_scores, 0.0, 4.0)

        # 2. Adaptive Feature Weighting (14 Keystroke Features)
        weights = np.zeros(len(test))
        # Dwell features: indices 0-4 (mean, std, median, min, max)
        weights[0:5] = 1.3
        # Flight features: indices 5-10 (UD mean/std/med, DD mean/std/med)
        weights[5:11] = 1.4
        # Typing cadence & rhythm: indices 11-13 (speed, pauses, backspaces)
        weights[11:14] = 1.2

        weight_sum = np.sum(weights)
        if weight_sum > 0:
            weighted_avg_z = float(np.sum(capped_z * weights) / weight_sum)
        else:
            weighted_avg_z = 2.0

        # 3. Calibrated Sigmoid Anomaly Score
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
        for idx in range(len(FEATURE_NAMES)):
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
