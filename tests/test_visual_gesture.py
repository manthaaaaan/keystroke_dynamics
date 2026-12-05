import unittest
import json
import sqlite3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from backend.database import get_connection, init_db
from backend.visual_gesture_verifier import (
    SUPPORTED_GESTURES,
    PRESET_SIGNATURES,
    validate_sequence,
    compute_timing_profile,
    verify_gesture_sequence,
    save_visual_gesture_template,
    get_user_visual_gesture_templates,
    get_visual_gesture_template_by_id,
    delete_visual_gesture_template,
    log_visual_gesture_shadow_verification,
    get_visual_gesture_shadow_logs
)
from backend.authentication_engine import AuthenticationEngine


class TestVisualGesturePhase22(unittest.TestCase):
    """
    Comprehensive Test Suite for Phase 2.2:
    Visual Gesture Signature Enrollment, Dynamic Timing Profiles,
    Sequence Verification, Database Persistence, and Authentication Safety.
    """

    @classmethod
    def setUpClass(cls):
        init_db()
        # Seed test user if not existing
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE username = 'test_gesture_user'")
        if not cursor.fetchone():
            cursor.execute("""
                INSERT INTO users (username, password_hash, full_name, created_at, is_enrolled)
                VALUES ('test_gesture_user', 'testhash', 'Test Gesture User', '2026-11-24T00:00:00', 1)
            """)
            conn.commit()
        conn.close()

    def test_01_supported_gestures_and_presets(self):
        """Verify the 4 preset gestures and predefined example signatures."""
        expected_gestures = {"DOUBLE_BLINK", "TRIPLE_BLINK", "INDEX_FINGER_RAISED", "OPEN_PALM"}
        self.assertEqual(SUPPORTED_GESTURES, expected_gestures)

        self.assertEqual(len(PRESET_SIGNATURES), 4)
        for preset in PRESET_SIGNATURES:
            self.assertIn("id", preset)
            self.assertIn("name", preset)
            self.assertIn("sequence", preset)
            self.assertEqual(len(preset["sequence"]), 1, f"Preset {preset['name']} must contain exactly 1 gesture.")
            is_valid, msg = validate_sequence(preset["sequence"], mode="preset")
            self.assertTrue(is_valid, f"Preset {preset['name']} failed validation: {msg}")

    def test_02_custom_sequence_validation(self):
        """Verify length bounds (2 to 5) and token validation for custom sequences."""
        # Valid sequences
        self.assertTrue(validate_sequence(["DOUBLE_BLINK", "OPEN_PALM"], mode="custom")[0])
        self.assertTrue(validate_sequence(["INDEX_FINGER_RAISED", "DOUBLE_BLINK", "OPEN_PALM"], mode="custom")[0])
        self.assertTrue(validate_sequence(["OPEN_PALM", "DOUBLE_BLINK", "INDEX_FINGER_RAISED", "TRIPLE_BLINK", "OPEN_PALM"], mode="custom")[0])

        # Under min length (< 2) for custom mode
        is_valid, msg = validate_sequence(["DOUBLE_BLINK"], mode="custom")
        self.assertFalse(is_valid)
        self.assertIn("at least 2", msg)

        # Exceeds max length (> 5) for custom mode
        is_valid, msg = validate_sequence(["OPEN_PALM"] * 6, mode="custom")
        self.assertFalse(is_valid)
        self.assertIn("cannot exceed 5", msg)

        # Invalid token
        is_valid, msg = validate_sequence(["DOUBLE_BLINK", "THUMBS_UP"], mode="custom")
        self.assertFalse(is_valid)
        self.assertIn("Unsupported gesture token", msg)

    def test_02b_preset_sequence_validation(self):
        """Verify that preset mode enforces exactly one recognized gesture token."""
        # Valid 1-token preset sequences
        for gesture in ["DOUBLE_BLINK", "TRIPLE_BLINK", "OPEN_PALM", "INDEX_FINGER_RAISED"]:
            is_valid, msg = validate_sequence([gesture], mode="preset")
            self.assertTrue(is_valid, f"Preset '{gesture}' should be valid: {msg}")

        # Multi-token sequences rejected in preset mode
        is_valid, msg = validate_sequence(["DOUBLE_BLINK", "OPEN_PALM"], mode="preset")
        self.assertFalse(is_valid)
        self.assertIn("exactly one gesture", msg)

        # Empty sequence rejected
        is_valid, msg = validate_sequence([], mode="preset")
        self.assertFalse(is_valid)

        # Unsupported token rejected
        is_valid, msg = validate_sequence(["UNKNOWN_GESTURE"], mode="preset")
        self.assertFalse(is_valid)

    def test_03_three_attempt_timing_profile_calculation(self):
        """Verify computation of interval means, standard deviations, and duration baselines from 3 attempts."""
        attempts = [
            {"tokens": ["DOUBLE_BLINK", "INDEX_FINGER_RAISED", "OPEN_PALM"], "timestamps": [1000.0, 1800.0, 2700.0]},  # Δt: 800, 900
            {"tokens": ["DOUBLE_BLINK", "INDEX_FINGER_RAISED", "OPEN_PALM"], "timestamps": [2000.0, 2820.0, 3750.0]},  # Δt: 820, 930
            {"tokens": ["DOUBLE_BLINK", "INDEX_FINGER_RAISED", "OPEN_PALM"], "timestamps": [5000.0, 5780.0, 6680.0]},  # Δt: 780, 900
        ]

        profile = compute_timing_profile(attempts)
        self.assertEqual(profile["sequence_length"], 3)
        self.assertEqual(profile["num_attempts"], 3)
        self.assertEqual(len(profile["intervals_mean"]), 2)
        self.assertAlmostEqual(profile["intervals_mean"][0], 800.0, delta=20.0)
        self.assertAlmostEqual(profile["intervals_mean"][1], 910.0, delta=20.0)
        self.assertGreaterEqual(profile["intervals_std"][0], 150.0)  # Safe std floor applied

        # Insufficient attempts (< 3) must raise ValueError
        with self.assertRaises(ValueError):
            compute_timing_profile(attempts[:2])

    def test_04_verification_exact_match(self):
        """Verify that an exact sequence performed with normal timing produces MATCH."""
        template = {
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timing_profile": {
                "sequence_length": 2,
                "intervals_mean": [850.0],
                "intervals_std": [180.0],
                "total_duration_mean": 850.0,
                "total_duration_std": 250.0
            }
        }
        attempt = {
            "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timestamps": [1000.0, 1870.0]  # Δt: 870ms (deviation: 20ms)
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MATCH")
        self.assertTrue(result["token_match"])
        self.assertTrue(result["timing_match"])
        self.assertGreaterEqual(result["match_score"], 0.85)
        self.assertIn("verified successfully", result["explanation"].lower())
        self.assertIn("experimental behavioral signature", result["explanation"].lower())

    def test_04b_verification_single_gesture_preset_match(self):
        """Verify that a single-gesture preset signature verifies successfully with MATCH."""
        template = {
            "sequence": ["OPEN_PALM"],
            "timing_profile": {
                "sequence_length": 1,
                "intervals_mean": [],
                "intervals_std": [],
                "total_duration_mean": 0.0,
                "total_duration_std": 0.0
            }
        }
        attempt = {
            "tokens": ["OPEN_PALM"],
            "timestamps": [1500.0]
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MATCH")
        self.assertTrue(result["token_match"])
        self.assertTrue(result["timing_match"])
        self.assertEqual(result["timing_score"], 1.0)
        self.assertGreaterEqual(result["match_score"], 0.90)

    def test_04c_verification_single_gesture_preset_token_mismatch(self):
        """Verify that performing a different gesture for a single-gesture preset produces MISMATCH."""
        template = {
            "sequence": ["DOUBLE_BLINK"],
            "timing_profile": {
                "sequence_length": 1,
                "intervals_mean": [],
                "intervals_std": []
            }
        }
        attempt = {
            "tokens": ["OPEN_PALM"],
            "timestamps": [1500.0]
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MISMATCH")
        self.assertFalse(result["token_match"])

    def test_05_verification_order_mismatch(self):
        """Verify that swapping gesture order produces MISMATCH."""
        template = {
            "sequence": ["INDEX_FINGER_RAISED", "DOUBLE_BLINK"],
            "timing_profile": {"intervals_mean": [700.0], "intervals_std": [150.0]}
        }
        attempt = {
            "tokens": ["DOUBLE_BLINK", "INDEX_FINGER_RAISED"],  # Inverted order
            "timestamps": [1000.0, 1700.0]
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MISMATCH")
        self.assertFalse(result["token_match"])
        self.assertIn("mismatch at step 1", result["explanation"].lower())

    def test_06_verification_missing_gestures(self):
        """Verify that an incomplete sequence produces INSUFFICIENT_DATA."""
        template = {
            "sequence": ["OPEN_PALM", "INDEX_FINGER_RAISED", "TRIPLE_BLINK"],
            "timing_profile": {"intervals_mean": [600.0, 700.0], "intervals_std": [150.0, 150.0]}
        }
        attempt = {
            "tokens": ["OPEN_PALM", "INDEX_FINGER_RAISED"],  # Missing 3rd step
            "timestamps": [1000.0, 1600.0]
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "INSUFFICIENT_DATA")
        self.assertIn("incomplete sequence", result["explanation"].lower())

    def test_07_verification_extra_spurious_gestures(self):
        """Verify that additional spurious gestures produce MISMATCH."""
        template = {
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timing_profile": {"intervals_mean": [800.0], "intervals_std": [150.0]}
        }
        attempt = {
            "tokens": ["DOUBLE_BLINK", "OPEN_PALM", "INDEX_FINGER_RAISED"],  # Extra gesture
            "timestamps": [1000.0, 1800.0, 2500.0]
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MISMATCH")
        self.assertIn("additional spurious gestures", result["explanation"].lower())

    def test_08_verification_timing_anomaly(self):
        """Verify that an extremely delayed execution produces MISMATCH due to timing anomaly."""
        template = {
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timing_profile": {
                "intervals_mean": [600.0],
                "intervals_std": [150.0]
            }
        }
        attempt = {
            "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timestamps": [1000.0, 6000.0]  # Δt: 5000ms (deviation: 4400ms >> threshold)
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MISMATCH")
        self.assertTrue(result["token_match"])
        self.assertFalse(result["timing_match"])
        self.assertIn("timing anomaly", result["explanation"].lower())

    def test_09_database_persistence_and_shadow_logging(self):
        """Verify template storage, retrieval, soft-deletion, and shadow verification logging."""
        username = "test_gesture_user"
        sig_name = "Unit Test Template"
        seq = ["DOUBLE_BLINK", "INDEX_FINGER_RAISED"]
        timing = {"intervals_mean": [750.0], "intervals_std": [160.0]}

        # 1. Save template
        saved = save_visual_gesture_template(username, sig_name, seq, timing, attempts_count=3)
        self.assertIn("id", saved)
        template_id = saved["id"]

        # 2. Retrieve user templates
        templates = get_user_visual_gesture_templates(username)
        self.assertTrue(any(t["id"] == template_id for t in templates))

        # 3. Retrieve single template
        fetched = get_visual_gesture_template_by_id(template_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["signature_name"], sig_name)
        self.assertEqual(fetched["sequence"], seq)

        # 4. Log shadow verification
        log_id = log_visual_gesture_shadow_verification(
            username=username,
            signature_name=sig_name,
            attempted_sequence=seq,
            expected_sequence=seq,
            result="MATCH",
            match_score=0.92,
            timing_score=0.88,
            explanation="Test shadow verification entry",
            template_id=template_id
        )
        self.assertGreater(log_id, 0)

        # 5. Fetch recent shadow logs
        logs = get_visual_gesture_shadow_logs(limit=10)
        self.assertTrue(any(l["id"] == log_id for l in logs))

        # 6. Delete template
        deleted = delete_visual_gesture_template(template_id)
        self.assertTrue(deleted)
        active_templates = get_user_visual_gesture_templates(username)
        self.assertFalse(any(t["id"] == template_id for t in active_templates))

    def test_10_authentication_safety_regression_check(self):
        """
        CRITICAL SAFETY VERIFICATION:
        Confirm that adding visual gesture verification does not alter existing
        authentication weights or decisions.
        """
        engine = AuthenticationEngine()

        # Check ensemble weights
        self.assertEqual(engine.ensemble_scorer.default_w_anomaly, 1.0)
        self.assertEqual(engine.ensemble_scorer.default_w_xgb, 0.0)
        self.assertEqual(engine.ensemble_scorer.default_w_siamese, 0.0)

        # Confirm anomaly detector remains the sole authentication authority
        auth_res = engine.authenticate(
            username="alice_admin",
            password="wrong_password",
            raw_keystrokes=[],
            raw_mouse=[]
        )
        self.assertEqual(auth_res["decision"], "DENIED")
        self.assertIn("Invalid credentials", auth_res["reason"])


if __name__ == "__main__":
    unittest.main()
