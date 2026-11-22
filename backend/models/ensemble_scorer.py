"""
Multi-Tier Behavioral Biometric Ensemble Scorer
===============================================
Combines evidence from:
  1. Statistical Anomaly Detection (BehavioralAnomalyDetector: Z-score + Sigmoid)
  2. Deep Metric Learning (Siamese MLP: similarity score mapped to distance equivalent)
  3. Discriminative Multi-Class Classifier (XGBoost: claimed user posterior probability)

By default:
  - ENSEMBLE_WEIGHT_ANOMALY = 1.0
  - ENSEMBLE_WEIGHT_XGB     = 0.0
  - ENSEMBLE_WEIGHT_SIAMESE = 0.0

This default configuration mathematically guarantees 100% equivalence to the
original production decision logic. Disabling the deep learning model restores
the exact baseline behavior with zero side effects.
"""

from typing import Dict, Any, Optional, Tuple
from backend.config import (
    THRESHOLD_AUTHENTICATED,
    THRESHOLD_STEP_UP_2FA,
    ENSEMBLE_WEIGHT_ANOMALY,
    ENSEMBLE_WEIGHT_XGB,
    ENSEMBLE_WEIGHT_SIAMESE,
)


class EnsembleScorer:
    """
    Transparent, configurable evidence fusion engine.
    """

    def __init__(
        self,
        weight_anomaly: float = ENSEMBLE_WEIGHT_ANOMALY,
        weight_xgb: float = ENSEMBLE_WEIGHT_XGB,
        weight_siamese: float = ENSEMBLE_WEIGHT_SIAMESE,
        threshold_auth: float = THRESHOLD_AUTHENTICATED,
        threshold_step_up: float = THRESHOLD_STEP_UP_2FA,
    ):
        self.default_w_anomaly = float(weight_anomaly)
        self.default_w_xgb = float(weight_xgb)
        self.default_w_siamese = float(weight_siamese)
        self.threshold_auth = float(threshold_auth)
        self.threshold_step_up = float(threshold_step_up)

    def fuse(
        self,
        anomaly_score: float,
        xgb_prob: Optional[float] = None,
        siamese_similarity: Optional[float] = None,
        custom_weights: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, Any]:
        """
        Fuses available biometric scores into an ensemble anomaly score and access decision.

        Args:
            anomaly_score: Raw anomaly score in [0.0, 1.0] from BehavioralAnomalyDetector.
                           (0.0 = exact cadence match, 1.0 = extreme anomaly)
            xgb_prob: Claimed user probability in [0.0, 1.0] from XGBoost.
                      Converted internally to anomaly distance: (1.0 - xgb_prob).
            siamese_similarity: Biometric similarity in [0.0, 1.0] from Siamese MLP.
                                Converted internally to anomaly distance: (1.0 - similarity).
            custom_weights: Optional tuple (w_anomaly, w_xgb, w_siamese) overriding defaults.

        Returns:
            Dict containing:
              - fused_anomaly_score: final combined anomaly score in [0.0, 1.0]
              - trust_score: trust percentage (100 * (1 - fused_score))
              - decision: 'GRANTED', 'STEP_UP_2FA', or 'DENIED'
              - risk_level: 'LOW', 'MODERATE', or 'CRITICAL'
              - decision_message: human-readable explanation
              - weights_configured: configured weights
              - weights_applied: dynamically normalized weights applied
              - components: breakdown of individual model contributions
        """
        if custom_weights:
            w_a, w_x, w_s = [max(0.0, float(w)) for w in custom_weights]
        else:
            w_a = self.default_w_anomaly
            w_x = self.default_w_xgb
            w_s = self.default_w_siamese

        weights_configured = {
            "anomaly": round(w_a, 4),
            "xgb": round(w_x, 4),
            "siamese": round(w_s, 4),
        }

        # Component distances (all in [0.0, 1.0] where 0 is genuine, 1 is anomalous)
        comp_scores: Dict[str, Optional[float]] = {
            "anomaly": float(anomaly_score),
            "xgb": None,
            "siamese": None,
        }

        # Check availability of supplementary models
        active_w_a = w_a
        active_w_x = 0.0
        active_w_s = 0.0

        if w_x > 0.0 and xgb_prob is not None:
            comp_scores["xgb"] = float(max(0.0, min(1.0, 1.0 - xgb_prob)))
            active_w_x = w_x

        if w_s > 0.0 and siamese_similarity is not None:
            comp_scores["siamese"] = float(max(0.0, min(1.0, 1.0 - siamese_similarity)))
            active_w_s = w_s

        # Normalization of active weights
        total_active = active_w_a + active_w_x + active_w_s
        if total_active <= 0.0:
            # Fallback guarantee: pure anomaly detection
            applied_w_a = 1.0
            applied_w_x = 0.0
            applied_w_s = 0.0
        else:
            applied_w_a = active_w_a / total_active
            applied_w_x = active_w_x / total_active
            applied_w_s = active_w_s / total_active

        weights_applied = {
            "anomaly": round(applied_w_a, 4),
            "xgb": round(applied_w_x, 4),
            "siamese": round(applied_w_s, 4),
        }

        # Compute fused anomaly score
        fused = applied_w_a * comp_scores["anomaly"]
        if applied_w_x > 0.0 and comp_scores["xgb"] is not None:
            fused += applied_w_x * comp_scores["xgb"]
        if applied_w_s > 0.0 and comp_scores["siamese"] is not None:
            fused += applied_w_s * comp_scores["siamese"]

        fused_score = round(float(max(0.0, min(1.0, fused))), 4)
        trust_score = round(float((1.0 - fused_score) * 100.0), 1)

        # Decision threshold evaluation
        if fused_score <= self.threshold_auth:
            decision = "GRANTED"
            risk_level = "LOW"
            msg = "Biometric Cadence Verified. Access Granted."
        elif fused_score <= self.threshold_step_up:
            decision = "STEP_UP_2FA"
            risk_level = "MODERATE"
            msg = "Moderate Behavioral Deviation Detected. Multi-Factor Challenge Required."
        else:
            decision = "DENIED"
            risk_level = "CRITICAL"
            msg = "Biometric Cadence Anomaly Exceeds Security Threshold. Access Denied (Impostor Alert)."

        return {
            "fused_anomaly_score": fused_score,
            "trust_score": trust_score,
            "decision": decision,
            "risk_level": risk_level,
            "decision_message": msg,
            "weights_configured": weights_configured,
            "weights_applied": weights_applied,
            "component_scores": comp_scores,
        }
