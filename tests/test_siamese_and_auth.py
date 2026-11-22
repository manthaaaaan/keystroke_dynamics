"""
Unit and Integration Test Suite for Siamese MLP & Multi-Tier Authentication
===========================================================================
Validates:
1. Exact zero-weight equivalence with legacy decision logic
2. Independent Siamese MLP inference (embeddings, distances, cosine similarities)
3. Genuine user verification against gallery
4. Impostor user rejection against gallery
5. Missing and malformed feature vectors handling
6. Users with insufficient enrollment samples (<2 samples)
7. Graceful degradation when model artifacts are missing
8. Corrupted artifact resilience
"""

import os
import sys
import tempfile
from pathlib import Path
import unittest
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from backend.feature_extraction import FEATURE_NAMES
from backend.models.siamese_mlp import SiameseMLPAuthenticator
from backend.models.ensemble_scorer import EnsembleScorer
from backend.authentication_engine import AuthenticationEngine


class TestSiameseMLPAndAuth(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = AuthenticationEngine()
        cls.siamese = SiameseMLPAuthenticator()

    # -------------------------------------------------------------------------
    # TEST 1: Exact zero-weight equivalence with legacy decision logic
    # -------------------------------------------------------------------------
    def test_zero_weight_exact_equivalence(self):
        """
        Verify that with default weights (anomaly=1.0, xgb=0.0, siamese=0.0),
        the fused decision, anomaly score, and trust score match the raw anomaly detector 100%.
        """
        scorer = EnsembleScorer(weight_anomaly=1.0, weight_xgb=0.0, weight_siamese=0.0)

        test_cases = [0.12, 0.34, 0.35, 0.36, 0.64, 0.65, 0.66, 0.95]
        for a_score in test_cases:
            fused = scorer.fuse(
                anomaly_score=a_score,
                xgb_prob=0.99,            # Deliberately divergent XGBoost signal
                siamese_similarity=0.01,  # Deliberately divergent Siamese signal
            )
            # Fused score must ignore XGB and Siamese completely
            self.assertEqual(fused["fused_anomaly_score"], round(a_score, 4))
            self.assertEqual(fused["trust_score"], round((1.0 - a_score) * 100.0, 1))

            if a_score <= 0.35:
                self.assertEqual(fused["decision"], "GRANTED")
                self.assertEqual(fused["risk_level"], "LOW")
            elif a_score <= 0.65:
                self.assertEqual(fused["decision"], "STEP_UP_2FA")
                self.assertEqual(fused["risk_level"], "MODERATE")
            else:
                self.assertEqual(fused["decision"], "DENIED")
                self.assertEqual(fused["risk_level"], "CRITICAL")

            # Check applied weights
            self.assertEqual(fused["weights_applied"]["anomaly"], 1.0)
            self.assertEqual(fused["weights_applied"]["xgb"], 0.0)
            self.assertEqual(fused["weights_applied"]["siamese"], 0.0)

    # -------------------------------------------------------------------------
    # TEST 2: Independent Siamese MLP inference (embeddings, distances, similarities)
    # -------------------------------------------------------------------------
    def test_siamese_pairwise_similarity(self):
        """
        Test that Siamese computes valid embeddings and metrics on unit hypersphere.
        """
        self.assertTrue(self.siamese.is_loaded, "Siamese MLP should be loaded for unit tests.")

        # Identical vector comparison
        vec = [82.0, 10.0, 80.0, 60.0, 110.0, 95.0, 15.0, 90.0, 180.0, 20.0, 175.0, 5.0, 0.05, 0.0]
        res_self = self.siamese.compute_pairwise_similarity(vec, vec)

        self.assertTrue(res_self["available"])
        self.assertAlmostEqual(res_self["euclidean_distance"], 0.0, places=3)
        self.assertAlmostEqual(res_self["cosine_similarity"], 1.0, places=3)
        self.assertAlmostEqual(res_self["similarity_score"], 1.0, places=3)
        self.assertTrue(res_self["is_match"])

        # Dissimilar vector comparison
        vec_diff = [280.0, 45.0, 275.0, 200.0, 390.0, 410.0, 55.0, 400.0, 690.0, 70.0, 680.0, 1.2, 0.40, 0.25]
        res_diff = self.siamese.compute_pairwise_similarity(vec, vec_diff)

        self.assertTrue(res_diff["available"])
        self.assertGreater(res_diff["euclidean_distance"], 0.3)
        self.assertLess(res_diff["similarity_score"], res_self["similarity_score"])

    # -------------------------------------------------------------------------
    # TEST 3: Genuine user verification against gallery
    # -------------------------------------------------------------------------
    def test_genuine_user_gallery_match(self):
        """
        Verify that genuine user biometric samples match their own gallery.
        """
        import pandas as pd
        csv_path = BASE_DIR / "data" / "extracted_keystroke_features.csv"
        df = pd.read_csv(csv_path)

        u_samples = df[df["subject"] == "user_41"][FEATURE_NAMES].head(10).values.tolist()
        gallery = u_samples[:5]
        probe_genuine = u_samples[6]

        # Verify at balanced EER threshold (0.9568)
        res = self.siamese.verify_against_gallery(probe_genuine, gallery, threshold=0.9568)
        self.assertTrue(res["available"])
        self.assertTrue(res["is_match"])
        self.assertGreaterEqual(res["similarity_score"], res["threshold"])
        self.assertLessEqual(res["anomaly_score_equiv"], 1.0 - res["threshold"])

    # -------------------------------------------------------------------------
    # TEST 4: Impostor verification against gallery
    # -------------------------------------------------------------------------
    def test_impostor_user_gallery_rejection(self):
        """
        Verify that an impostor subject is rejected against another user's gallery.
        """
        import pandas as pd
        csv_path = BASE_DIR / "data" / "extracted_keystroke_features.csv"
        df = pd.read_csv(csv_path)

        u_gallery = df[df["subject"] == "user_41"][FEATURE_NAMES].head(5).values.tolist()
        probe_impostor = df[df["subject"] == "user_36"][FEATURE_NAMES].iloc[0].tolist()

        res = self.siamese.verify_against_gallery(probe_impostor, u_gallery)
        self.assertTrue(res["available"])
        self.assertFalse(res["is_match"], "Impostor should not match genuine gallery")
        self.assertLess(res["similarity_score"], res["threshold"])



    # -------------------------------------------------------------------------
    # TEST 5: Missing or invalid feature vectors handling
    # -------------------------------------------------------------------------
    def test_invalid_and_missing_features(self):
        """
        Verify graceful error handling on truncated or non-numeric feature inputs.
        """
        # Empty vector
        res1 = self.siamese.verify_against_gallery([], [[1.0] * 14])
        self.assertFalse(res1["available"])
        self.assertIsNone(res1["similarity_score"])

        # Truncated feature vector (e.g. 5 features instead of 14)
        res2 = self.siamese.verify_against_gallery([1.0, 2.0, 3.0, 4.0, 5.0], [[1.0] * 14])
        self.assertFalse(res2["available"])
        self.assertIsNone(res2["similarity_score"])

        # Empty gallery
        res3 = self.siamese.verify_against_gallery([1.0] * 14, [])
        self.assertFalse(res3["available"])

    # -------------------------------------------------------------------------
    # TEST 6: Users with insufficient enrollment samples
    # -------------------------------------------------------------------------
    def test_insufficient_enrollment_handling(self):
        """
        Verify behavior when gallery has fewer than minimum required samples.
        """
        probe = [80.0] * 14
        # 0 samples
        res_empty = self.siamese.verify_against_gallery(probe, [])
        self.assertFalse(res_empty["available"])
        self.assertIn("No enrolled", res_empty["reason"])

    # -------------------------------------------------------------------------
    # TEST 7: Application startup when model artifacts are missing
    # -------------------------------------------------------------------------
    def test_missing_artifacts_startup(self):
        """
        Verify SiameseMLPAuthenticator initializes safely without error when model files don't exist.
        """
        non_existent = Path(tempfile.gettempdir()) / "non_existent_siamese_model.pt"
        clean_auth = SiameseMLPAuthenticator(
            model_path=non_existent,
            scaler_path=non_existent,
            config_path=non_existent,
            metrics_path=non_existent,
        )
        self.assertFalse(clean_auth.is_loaded)
        # Verify calls fail gracefully
        res = clean_auth.verify_against_gallery([1.0] * 14, [[1.0] * 14])
        self.assertFalse(res["available"])
        self.assertIsNone(res["similarity_score"])

    # -------------------------------------------------------------------------
    # TEST 8: Corrupted artifact resilience
    # -------------------------------------------------------------------------
    def test_corrupted_model_resilience(self):
        """
        Verify corrupted model weight file does not crash the system.
        """
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            f.write(b"CORRUPTED BYTES THIS IS NOT A PYTORCH STATE DICT")
            corrupt_path = Path(f.name)

        try:
            auth = SiameseMLPAuthenticator(model_path=corrupt_path)
            self.assertFalse(auth.is_loaded)
        finally:
            if corrupt_path.exists():
                os.remove(corrupt_path)

    # -------------------------------------------------------------------------
    # TEST 9: Full AuthenticationEngine end-to-end integration
    # -------------------------------------------------------------------------
    def test_engine_authenticate_integration(self):
        """
        Test that engine.authenticate returns all expected keys including
        siamese_verification and ensemble_fusion without altering existing decision fields.
        """
        # Register a temporary test user
        uname = "test_siamese_user_99"
        self.engine.register_user(uname, "pass123", "Siamese Integration Test")

        # Simulate 3 enrollment sessions
        sim_keys = []
        t = 1000.0
        for ch in "quick brown fox":
            sim_keys.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": t})
            sim_keys.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": t + 80.0})
            t += 180.0

        for _ in range(3):
            self.engine.enroll_sample(uname, sim_keys, [])

        # Authenticate
        auth_res = self.engine.authenticate(uname, "pass123", sim_keys, [], ground_truth_label="genuine")

        self.assertIn("decision", auth_res)
        self.assertIn("trust_score", auth_res)
        self.assertIn("anomaly_score", auth_res)
        self.assertIn("xgb_verification", auth_res)
        self.assertIn("siamese_verification", auth_res)
        self.assertIn("ensemble_fusion", auth_res)
        self.assertTrue(auth_res["siamese_verification"]["shadow_mode"])

        # Clean up
        self.engine.delete_user(uname)

    # -------------------------------------------------------------------------
    # TEST 10: Phase 2 Median aggregation across odd, even, and single sample galleries
    # -------------------------------------------------------------------------
    def test_median_aggregation_odd_and_even_sizes(self):
        """
        Verify that gallery aggregation uses median similarity correctly for
        single sample (K=1), even K (K=2, 4), and odd K (K=3, 5).
        """
        import pandas as pd
        csv_path = BASE_DIR / "data" / "extracted_keystroke_features.csv"
        df = pd.read_csv(csv_path)

        u_samples = df[df["subject"] == "user_41"][FEATURE_NAMES].head(10).values.tolist()
        probe = u_samples[0]

        # 1. Single sample gallery (K=1)
        res_k1 = self.siamese.verify_against_gallery(probe, [u_samples[1]])
        self.assertTrue(res_k1["available"])
        self.assertEqual(res_k1["gallery_size"], 1)
        self.assertEqual(res_k1["aggregation_method"], "median")
        self.assertEqual(res_k1["similarity_score"], res_k1["median_similarity"])

        # 2. Even gallery (K=2)
        res_k2 = self.siamese.verify_against_gallery(probe, u_samples[1:3])
        self.assertEqual(res_k2["gallery_size"], 2)
        self.assertEqual(res_k2["aggregation_method"], "median")
        self.assertEqual(res_k2["similarity_score"], res_k2["median_similarity"])

        # 3. Odd gallery (K=3)
        res_k3 = self.siamese.verify_against_gallery(probe, u_samples[1:4])
        self.assertEqual(res_k3["gallery_size"], 3)
        self.assertEqual(res_k3["aggregation_method"], "median")
        self.assertEqual(res_k3["similarity_score"], res_k3["median_similarity"])

        # 4. Even gallery (K=4)
        res_k4 = self.siamese.verify_against_gallery(probe, u_samples[1:5])
        self.assertEqual(res_k4["gallery_size"], 4)
        self.assertEqual(res_k4["aggregation_method"], "median")
        self.assertEqual(res_k4["similarity_score"], res_k4["median_similarity"])

        # 5. Odd gallery (K=5)
        res_k5 = self.siamese.verify_against_gallery(probe, u_samples[1:6])
        self.assertEqual(res_k5["gallery_size"], 5)
        self.assertEqual(res_k5["aggregation_method"], "median")
        self.assertEqual(res_k5["similarity_score"], res_k5["median_similarity"])

    # -------------------------------------------------------------------------
    # TEST 11: Phase 2 Security Guard - Maximum similarity forbidden as decision score
    # -------------------------------------------------------------------------
    def test_max_aggregation_forbidden_guard(self):
        """
        Verify that attempting to configure 'max' or 'maximum' aggregation is strictly
        forbidden and safely overridden to median similarity to prevent FAR inflation.
        """
        import pandas as pd
        csv_path = BASE_DIR / "data" / "extracted_keystroke_features.csv"
        df = pd.read_csv(csv_path)

        u_samples = df[df["subject"] == "user_41"][FEATURE_NAMES].head(6).values.tolist()
        probe = u_samples[0]
        gallery = u_samples[1:6]

        # Explicitly request 'max'
        res_max = self.siamese.verify_against_gallery(probe, gallery, aggregation_method="max")
        self.assertEqual(res_max["aggregation_method"], "median", "Requesting 'max' must be overridden to median")
        self.assertEqual(res_max["similarity_score"], res_max["median_similarity"])

        # Explicitly request 'maximum'
        res_maximum = self.siamese.verify_against_gallery(probe, gallery, aggregation_method="maximum")
        self.assertEqual(res_maximum["aggregation_method"], "median", "Requesting 'maximum' must be overridden to median")
        self.assertEqual(res_maximum["similarity_score"], res_maximum["median_similarity"])

    # -------------------------------------------------------------------------
    # TEST 12: Phase 2 Configurable aggregation (Mean, Top-2 Mean, Composite)
    # -------------------------------------------------------------------------
    def test_configurable_aggregation(self):
        """
        Verify that alternative research aggregation methods remain configurable.
        """
        import pandas as pd
        csv_path = BASE_DIR / "data" / "extracted_keystroke_features.csv"
        df = pd.read_csv(csv_path)

        u_samples = df[df["subject"] == "user_41"][FEATURE_NAMES].head(6).values.tolist()
        probe = u_samples[0]
        gallery = u_samples[1:6]

        # Mean aggregation
        res_mean = self.siamese.verify_against_gallery(probe, gallery, aggregation_method="mean")
        self.assertEqual(res_mean["aggregation_method"], "mean")
        self.assertEqual(res_mean["similarity_score"], res_mean["mean_similarity"])

        # Composite aggregation
        res_comp = self.siamese.verify_against_gallery(probe, gallery, aggregation_method="composite_0.7_0.3")
        self.assertEqual(res_comp["aggregation_method"], "composite_0.7_0.3")

    # -------------------------------------------------------------------------
    # TEST 13: Phase 2 Shadow Mode - Zero Influence on Access Decisions
    # -------------------------------------------------------------------------
    def test_shadow_mode_decision_isolation(self):
        """
        Verify that Siamese similarity scores NEVER modify GRANTED, STEP_UP_2FA, or DENIED decisions.
        Decision authority is strictly 100% BehavioralAnomalyDetector.
        """
        uname = "test_shadow_iso_user"
        self.engine.register_user(uname, "pass123", "Shadow Isolation Test")

        sim_keys = []
        t = 1000.0
        for ch in "quick brown fox":
            sim_keys.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": t})
            sim_keys.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": t + 80.0})
            t += 180.0

        for _ in range(3):
            self.engine.enroll_sample(uname, sim_keys, [])

        # Authenticate with identical timing (should be GRANTED)
        res_granted = self.engine.authenticate(uname, "pass123", sim_keys, [])
        self.assertEqual(res_granted["decision"], "GRANTED")
        self.assertEqual(res_granted["ensemble_fusion"]["weights_applied"]["anomaly"], 1.0)
        self.assertEqual(res_granted["ensemble_fusion"]["weights_applied"]["siamese"], 0.0)

        # Authenticate with wild anomaly timing (should be DENIED or STEP_UP_2FA regardless of Siamese)
        bad_keys = []
        t = 1000.0
        for ch in "quick brown fox":
            bad_keys.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": t})
            bad_keys.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": t + 500.0}) # 500ms dwell
            t += 1200.0

        res_anom = self.engine.authenticate(uname, "pass123", bad_keys, [])
        self.assertIn(res_anom["decision"], ["DENIED", "STEP_UP_2FA"])
        self.assertEqual(res_anom["ensemble_fusion"]["weights_applied"]["anomaly"], 1.0)
        self.assertEqual(res_anom["ensemble_fusion"]["weights_applied"]["siamese"], 0.0)

        self.engine.delete_user(uname)

    # -------------------------------------------------------------------------
    # TEST 14: Phase 2 Diagnostic Logging & Privacy
    # -------------------------------------------------------------------------
    def test_shadow_logging_and_privacy(self):
        """
        Verify that siamese_shadow_logs records diagnostic metadata without exposing
        passwords, raw keystroke events, or hashes.
        """
        from backend.database import get_connection
        conn = get_connection()
        cursor = conn.cursor()

        # Check table schema
        cursor.execute("PRAGMA table_info(siamese_shadow_logs)")
        cols = [r["name"] for r in cursor.fetchall()]

        self.assertIn("timestamp", cols)
        self.assertIn("claimed_user", cols)
        self.assertIn("similarity_score", cols)
        self.assertIn("gallery_size", cols)
        self.assertIn("aggregation_method", cols)
        self.assertIn("predicted_match", cols)
        self.assertIn("decision_threshold", cols)
        self.assertIn("existing_anomaly_score", cols)
        self.assertIn("existing_decision", cols)

        # Ensure NO sensitive columns exist
        forbidden = ["password", "password_hash", "keystroke_data", "mouse_data", "raw_keys"]
        for f in forbidden:
            self.assertNotIn(f, cols, f"Forbidden sensitive column '{f}' found in siamese_shadow_logs!")

        # Check that stats function executes cleanly
        stats = self.engine.get_siamese_shadow_stats()
        self.assertIn("total_evaluations", stats)
        self.assertIn("agreement_rate_pct", stats)
        self.assertIn("operating_threshold", stats)
        self.assertEqual(stats["operating_threshold"], 0.9888)
        self.assertEqual(stats["gallery_aggregation"], "median")
        self.assertIn("empirical_metrics", stats)

        conn.close()


if __name__ == "__main__":
    unittest.main()
