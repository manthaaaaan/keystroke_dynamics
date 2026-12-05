import unittest
import json
import sqlite3
import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from backend.server import app
from backend.database import get_connection, init_db
from backend.visual_gesture_verifier import (
    validate_sequence,
    compute_timing_profile,
    verify_gesture_sequence,
    save_visual_gesture_template,
    get_visual_gesture_template_by_id,
    delete_visual_gesture_template,
    get_user_visual_gesture_templates
)
from backend.authentication_engine import AuthenticationEngine


class TestVisualGestureSecurityRemediation(unittest.TestCase):
    """
    Dedicated Security & Verification Remediation Test Suite (Phase 2.2).
    Verifies IDOR protection, enrollment attempt validation, monotonic timing checks,
    independent timing acceptance gate, SQLite foreign key enforcement, and auth safety.
    """

    @classmethod
    def setUpClass(cls):
        init_db()
        cls.client = TestClient(app)

        # Seed test users
        conn = get_connection()
        cursor = conn.cursor()
        for uname, fname in [("sec_alice", "Alice Security"), ("sec_bob", "Bob Security")]:
            cursor.execute("SELECT id FROM users WHERE username = ?", (uname,))
            if not cursor.fetchone():
                cursor.execute("""
                    INSERT INTO users (username, password_hash, full_name, created_at, is_enrolled)
                    VALUES (?, 'testhash', ?, '2026-11-24T00:00:00', 1)
                """, (uname, fname))
        conn.commit()
        conn.close()

    def _create_test_template(self, username="sec_alice", sig_name="Sec Template"):
        """Helper to create a valid template for testing."""
        attempts = [
            {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
            {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 2820.0]},
            {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [3000.0, 3810.0]}
        ]
        profile = compute_timing_profile(["DOUBLE_BLINK", "OPEN_PALM"], attempts)
        saved = save_visual_gesture_template(
            username=username,
            signature_name=sig_name,
            sequence=["DOUBLE_BLINK", "OPEN_PALM"],
            timing_profile=profile,
            attempts_count=3
        )
        return saved

    # ------------------------------------------------------------------------
    # 1. IDOR and Authorization Checks
    # ------------------------------------------------------------------------

    def test_01_user_cannot_delete_another_users_template(self):
        """User B (sec_bob) must be rejected with 403 Forbidden when attempting to delete User A's template."""
        template = self._create_test_template(username="sec_alice", sig_name="Alice Confidential")
        t_id = template["id"]

        # Bob attempts to delete Alice's template
        resp = self.client.delete(
            f"/api/visual-gesture/templates/{t_id}?username=sec_bob",
            headers={"X-User-Identity": "sec_bob"}
        )
        self.assertEqual(resp.status_code, 403)
        self.assertIn("permission to delete another user's template", resp.json()["detail"])

        # Confirm template was NOT deleted
        fetched = get_visual_gesture_template_by_id(t_id)
        self.assertIsNotNone(fetched)
        self.assertTrue(fetched["is_active"])

    def test_02_unauthenticated_deletion_rejected(self):
        """Deleting a template without identity must return 401 Unauthorized."""
        template = self._create_test_template(username="sec_alice", sig_name="Alice Anon Test")
        t_id = template["id"]

        resp = self.client.delete(f"/api/visual-gesture/templates/{t_id}")
        self.assertEqual(resp.status_code, 401)
        self.assertIn("Authentication required", resp.json()["detail"])

    def test_03_authorized_owner_can_delete_template(self):
        """Alice (owner) can successfully delete her own template."""
        template = self._create_test_template(username="sec_alice", sig_name="Alice Delete Me")
        t_id = template["id"]

        resp = self.client.delete(
            f"/api/visual-gesture/templates/{t_id}?username=sec_alice",
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "success")

        # Confirm soft-deletion
        fetched = get_visual_gesture_template_by_id(t_id)
        self.assertIsNone(fetched)

    def test_04_user_cannot_view_another_users_templates(self):
        """Bob cannot list Alice's templates when claiming identity as sec_bob."""
        resp = self.client.get(
            "/api/visual-gesture/templates/sec_alice",
            headers={"X-User-Identity": "sec_bob"}
        )
        self.assertEqual(resp.status_code, 403)
        self.assertIn("Forbidden", resp.json()["detail"])

    def test_05_nonexistent_user_returns_404(self):
        """Requesting templates for a nonexistent user returns 404 Not Found."""
        resp = self.client.get(
            "/api/visual-gesture/templates/phantom_user_xyz",
            headers={"X-User-Identity": "phantom_user_xyz"}
        )
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_06_cross_user_shadow_log_inspection_rejected(self):
        """Bob cannot inspect Alice's scoped shadow verification logs."""
        resp = self.client.get(
            "/api/visual-gesture/logs?username=sec_alice",
            headers={"X-User-Identity": "sec_bob"}
        )
        self.assertEqual(resp.status_code, 403)
        self.assertIn("Forbidden", resp.json()["detail"])

    # ------------------------------------------------------------------------
    # 2. Enrollment Validation and Bypass Prevention
    # ------------------------------------------------------------------------

    def test_07_direct_timing_profile_injection_rejected(self):
        """Attempting to inject a synthetic timing_profile directly is rejected with 400."""
        payload = {
            "username": "sec_alice",
            "signature_name": "Injected Profile",
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timing_profile": {
                "sequence_length": 2,
                "intervals_mean": [500.0],
                "intervals_std": [150.0],
                "total_duration_mean": 500.0,
                "total_duration_std": 250.0
            }
        }
        resp = self.client.post(
            "/api/visual-gesture/template",
            json=payload,
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("strictly forbidden", resp.json()["detail"])

    def test_08_fewer_than_three_attempts_rejected(self):
        """Submitting fewer than 3 enrollment attempts returns 400 Bad Request."""
        payload = {
            "username": "sec_alice",
            "signature_name": "Too Few Attempts",
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "enrollment_attempts": [
                {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
                {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 2800.0]}
            ]
        }
        resp = self.client.post(
            "/api/visual-gesture/template",
            json=payload,
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("At least 3 valid", resp.json()["detail"])

    def test_09_mismatched_tokens_in_enrollment_attempts_rejected(self):
        """Enrollment attempt containing gestures different from claimed sequence is rejected."""
        payload = {
            "username": "sec_alice",
            "signature_name": "Mismatched Tokens",
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "enrollment_attempts": [
                {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
                {"tokens": ["DOUBLE_BLINK", "INDEX_FINGER_RAISED"], "timestamps": [2000.0, 2800.0]},  # Wrong token
                {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [3000.0, 3800.0]}
            ]
        }
        resp = self.client.post(
            "/api/visual-gesture/template",
            json=payload,
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("do not match the expected sequence", resp.json()["detail"])

    def test_10_negative_and_decreasing_timestamps_rejected(self):
        """Negative, zero, or non-monotonic timestamps in enrollment are rejected."""
        # Negative timestamp
        with self.assertRaises(ValueError) as cm:
            compute_timing_profile(
                ["DOUBLE_BLINK", "OPEN_PALM"],
                [
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [-100.0, 800.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 2800.0]}
                ]
            )
        self.assertIn("positive", str(cm.exception).lower())

        # Decreasing (non-monotonic) timestamp
        with self.assertRaises(ValueError) as cm:
            compute_timing_profile(
                ["DOUBLE_BLINK", "OPEN_PALM"],
                [
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 1000.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 2800.0]}
                ]
            )
        self.assertIn("non-monotonic", str(cm.exception).lower())

        # Zero interval (simultaneous)
        with self.assertRaises(ValueError) as cm:
            compute_timing_profile(
                ["DOUBLE_BLINK", "OPEN_PALM"],
                [
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1000.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 2800.0]}
                ]
            )
        self.assertIn("zero interval", str(cm.exception).lower())

    # ------------------------------------------------------------------------
    # 3. Verification Correctness and False MATCH Prevention
    # ------------------------------------------------------------------------

    def test_11_timing_score_of_zero_cannot_produce_match(self):
        """A timing score of 0.0 MUST ALWAYS return MISMATCH, never MATCH."""
        template = {
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timing_profile": {
                "sequence_length": 2,
                "intervals_mean": [500.0],
                "intervals_std": [150.0],
                "total_duration_mean": 500.0,
                "total_duration_std": 250.0
            }
        }
        # Attempt with interval = 1500ms (diff = 1000ms, z = 1000/150 = 6.67 >> 3.0 -> timing_score = 0.0)
        # Even if mean_abs_delta is 1000ms (< 1800ms old threshold), it MUST return MISMATCH!
        attempt = {
            "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timestamps": [1000.0, 2500.0]  # Δt = 1500ms (diff = 1000ms)
        }

        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MISMATCH")
        self.assertEqual(result["timing_score"], 0.0)
        self.assertFalse(result["timing_match"])
        self.assertTrue(result["token_match"])
        self.assertIn("failed behavioral timing verification", result["explanation"])

    def test_12_non_monotonic_timestamps_in_verification_return_mismatch(self):
        """Verification with chronologically reversed timestamps is rejected as MISMATCH."""
        template = {
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timing_profile": {"intervals_mean": [800.0], "intervals_std": [150.0]}
        }
        attempt = {
            "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timestamps": [2000.0, 1000.0]  # Chronological reversal
        }
        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MISMATCH")
        self.assertIn("non-monotonic", result["explanation"].lower())

    def test_13_zero_duration_interval_in_verification_return_mismatch(self):
        """Verification with identical timestamps (simultaneous execution) is rejected as MISMATCH."""
        template = {
            "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timing_profile": {"intervals_mean": [800.0], "intervals_std": [150.0]}
        }
        attempt = {
            "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
            "timestamps": [1000.0, 1000.0]  # Δt = 0
        }
        result = verify_gesture_sequence(template, attempt)
        self.assertEqual(result["result"], "MISMATCH")
        self.assertIn("zero interval", result["explanation"].lower())

    def test_14_nonexistent_template_verification_returns_404(self):
        """Verifying against nonexistent template ID returns 404."""
        resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": 999999,
                "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
                "timestamps": [1000.0, 1800.0]
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    # ------------------------------------------------------------------------
    # 4. Database Foreign Key Enforcement
    # ------------------------------------------------------------------------

    def test_15_sqlite_foreign_key_enforcement(self):
        """Verify that PRAGMA foreign_keys = ON is active and enforces referential integrity."""
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys")
        fk_status = cursor.fetchone()[0]
        self.assertEqual(fk_status, 1, "PRAGMA foreign_keys must be active (1)")

        # Create temporary user and template
        cursor.execute("""
            INSERT INTO users (username, password_hash, full_name, created_at, is_enrolled)
            VALUES ('temp_fk_user', 'hash', 'Temp User', '2026-11-24T00:00:00', 1)
        """)
        user_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO visual_gesture_templates (
                user_id, username, signature_name, sequence_json, timing_profile_json,
                enrollment_attempts_count, created_at, is_active
            ) VALUES (?, 'temp_fk_user', 'Cascade Test', '["DOUBLE_BLINK", "OPEN_PALM"]', '{}', 3, '2026-11-24T00:00:00', 1)
        """, (user_id,))
        template_id = cursor.lastrowid
        conn.commit()

        # Delete user -> CASCADE must delete the associated template
        cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()

        cursor.execute("SELECT id FROM visual_gesture_templates WHERE id = ?", (template_id,))
        self.assertIsNone(cursor.fetchone(), "Template should have been CASCADE deleted when user was deleted")
        conn.close()

    # ------------------------------------------------------------------------
    # 5. Authentication Isolation Invariant
    # ------------------------------------------------------------------------

    def test_16_authentication_safety_invariants(self):
        """Verify that ensemble weights and anomaly detector authority are 100% untouched."""
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        weights = data["ensemble_weights"]
        self.assertEqual(weights["anomaly"], 1.0)
        self.assertEqual(weights["xgb"], 0.0)
        self.assertEqual(weights["siamese"], 0.0)
        self.assertEqual(weights["visual_gesture"], 0.0)
        self.assertTrue(data.get("visual_gesture_shadow_mode"))

    # ------------------------------------------------------------------------
    # 6. Update Authorization Token Architecture (UX Redesign Security Gate)
    # ------------------------------------------------------------------------

    def test_17_update_without_token_rejected_403(self):
        """Direct PUT update without a valid update authorization token must return 403 Forbidden."""
        template = self._create_test_template(username="sec_alice", sig_name="No Token Update")
        t_id = template["id"]

        attempts = [
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [1000.0, 1800.0]},
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [2000.0, 2800.0]},
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [3000.0, 3800.0]}
        ]

        resp = self.client.put(
            f"/api/visual-gesture/templates/{t_id}",
            json={
                "username": "sec_alice",
                "signature_name": "New Name",
                "sequence": ["OPEN_PALM", "DOUBLE_BLINK"],
                "enrollment_attempts": attempts,
                "update_auth_token": ""  # Missing/empty token
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 403)
        self.assertIn("Update authorization token is strictly required", resp.json()["detail"])

    def test_18_verification_with_purpose_issues_update_auth_token(self):
        """Successful verification (MATCH) with purpose='update_authorization' must issue a token."""
        template = self._create_test_template(username="sec_alice", sig_name="Auth Token Test")
        t_id = template["id"]

        resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": t_id,
                "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
                "timestamps": [1000.0, 1810.0],
                "purpose": "update_authorization"
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["result"], "MATCH")
        self.assertIn("update_auth_token", data)
        self.assertTrue(len(data["update_auth_token"]) > 20)

    def test_19_mismatch_verification_does_not_issue_token(self):
        """Verification resulting in MISMATCH must NEVER issue an update authorization token."""
        template = self._create_test_template(username="sec_alice", sig_name="Mismatch Token Test")
        t_id = template["id"]

        resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": t_id,
                "tokens": ["OPEN_PALM", "DOUBLE_BLINK"],  # Inverted sequence
                "timestamps": [1000.0, 1810.0],
                "purpose": "update_authorization"
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["result"], "MISMATCH")
        self.assertNotIn("update_auth_token", data)

    def test_20_successful_update_consumes_token_single_use(self):
        """A valid token allows updating the signature, but is single-use and cannot be reused."""
        template = self._create_test_template(username="sec_alice", sig_name="Single Use Template")
        t_id = template["id"]

        # Step 1: Verify existing signature to obtain update token
        verify_resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": t_id,
                "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
                "timestamps": [1000.0, 1810.0],
                "purpose": "update_authorization"
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        token = verify_resp.json()["update_auth_token"]

        # Step 2: Use token to update template with new sequence
        new_attempts = [
            {"tokens": ["INDEX_FINGER_RAISED", "TRIPLE_BLINK"], "timestamps": [1000.0, 1900.0]},
            {"tokens": ["INDEX_FINGER_RAISED", "TRIPLE_BLINK"], "timestamps": [2000.0, 2900.0]},
            {"tokens": ["INDEX_FINGER_RAISED", "TRIPLE_BLINK"], "timestamps": [3000.0, 3900.0]}
        ]
        update_resp = self.client.put(
            f"/api/visual-gesture/templates/{t_id}",
            json={
                "username": "sec_alice",
                "signature_name": "Updated Alice Signature",
                "sequence": ["INDEX_FINGER_RAISED", "TRIPLE_BLINK"],
                "enrollment_attempts": new_attempts,
                "update_auth_token": token
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(update_resp.status_code, 200)
        updated_data = update_resp.json()["template"]
        self.assertEqual(updated_data["signature_name"], "Updated Alice Signature")
        self.assertEqual(updated_data["sequence"], ["INDEX_FINGER_RAISED", "TRIPLE_BLINK"])

        # Step 3: Attempting to reuse the exact same token MUST fail with 403 Forbidden
        reuse_resp = self.client.put(
            f"/api/visual-gesture/templates/{t_id}",
            json={
                "username": "sec_alice",
                "signature_name": "Reused Token Name",
                "sequence": ["INDEX_FINGER_RAISED", "TRIPLE_BLINK"],
                "enrollment_attempts": new_attempts,
                "update_auth_token": token
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(reuse_resp.status_code, 403)
        self.assertIn("Forbidden", reuse_resp.json()["detail"])

    def test_21_cross_user_update_rejected(self):
        """Token issued to User A cannot be used to update User B's template or by User B."""
        template_alice = self._create_test_template(username="sec_alice", sig_name="Alice Isolated")
        template_bob = self._create_test_template(username="sec_bob", sig_name="Bob Isolated")

        # Alice verifies her template to get a token
        verify_resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": template_alice["id"],
                "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
                "timestamps": [1000.0, 1810.0],
                "purpose": "update_authorization"
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        alice_token = verify_resp.json()["update_auth_token"]

        # Alice's token attempted against Bob's template
        new_attempts = [
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [1000.0, 1800.0]},
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [2000.0, 2800.0]},
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [3000.0, 3800.0]}
        ]
        resp = self.client.put(
            f"/api/visual-gesture/templates/{template_bob['id']}",
            json={
                "username": "sec_bob",
                "signature_name": "Bob Hacked",
                "sequence": ["OPEN_PALM", "DOUBLE_BLINK"],
                "enrollment_attempts": new_attempts,
                "update_auth_token": alice_token
            },
            headers={"X-User-Identity": "sec_bob"}
        )
        self.assertEqual(resp.status_code, 403)

    def test_22_update_rejects_client_timing_profile(self):
        """PUT endpoint must reject client-supplied timing_profile with 400 Bad Request."""
        template = self._create_test_template(username="sec_alice", sig_name="Reject Timing Profile")
        t_id = template["id"]

        verify_resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": t_id,
                "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
                "timestamps": [1000.0, 1810.0],
                "purpose": "update_authorization"
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        token = verify_resp.json()["update_auth_token"]

        new_attempts = [
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [1000.0, 1800.0]},
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [2000.0, 2800.0]},
            {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [3000.0, 3800.0]}
        ]
        resp = self.client.put(
            f"/api/visual-gesture/templates/{t_id}",
            json={
                "username": "sec_alice",
                "signature_name": "Forged Timing",
                "sequence": ["OPEN_PALM", "DOUBLE_BLINK"],
                "timing_profile": {"intervals_mean": [5.0]},
                "enrollment_attempts": new_attempts,
                "update_auth_token": token
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Client-supplied timing profiles are strictly forbidden", resp.json()["detail"])

    def test_23_update_requires_three_attempts(self):
        """PUT endpoint must require at least 3 valid enrollment attempts."""
        template = self._create_test_template(username="sec_alice", sig_name="Require 3 Attempts")
        t_id = template["id"]

        verify_resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": t_id,
                "tokens": ["DOUBLE_BLINK", "OPEN_PALM"],
                "timestamps": [1000.0, 1810.0],
                "purpose": "update_authorization"
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        token = verify_resp.json()["update_auth_token"]

        resp = self.client.put(
            f"/api/visual-gesture/templates/{t_id}",
            json={
                "username": "sec_alice",
                "signature_name": "Only 2 Attempts",
                "sequence": ["OPEN_PALM", "DOUBLE_BLINK"],
                "enrollment_attempts": [
                    {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [1000.0, 1800.0]},
                    {"tokens": ["OPEN_PALM", "DOUBLE_BLINK"], "timestamps": [2000.0, 2800.0]}
                ],
                "update_auth_token": token
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("At least 3 valid successful enrollment attempts are required", resp.json()["detail"])

    def test_24_cancelled_or_failed_update_preserves_old_template(self):
        """If update fails or is rejected, original template remains completely intact."""
        template = self._create_test_template(username="sec_alice", sig_name="Preserve Original")
        t_id = template["id"]

        # Attempt illegal update without valid token
        resp = self.client.put(
            f"/api/visual-gesture/templates/{t_id}",
            json={
                "username": "sec_alice",
                "signature_name": "Corrupted Name",
                "sequence": ["TRIPLE_BLINK", "OPEN_PALM"],
                "enrollment_attempts": [
                    {"tokens": ["TRIPLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
                    {"tokens": ["TRIPLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 2800.0]},
                    {"tokens": ["TRIPLE_BLINK", "OPEN_PALM"], "timestamps": [3000.0, 3800.0]}
                ],
                "update_auth_token": "bogus_token_12345"
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 403)

        # Check DB to confirm template is intact
        persisted = get_visual_gesture_template_by_id(t_id)
        self.assertEqual(persisted["signature_name"], "Preserve Original")
        self.assertEqual(persisted["sequence"], ["DOUBLE_BLINK", "OPEN_PALM"])

    def test_25_single_gesture_preset_enrollment_and_verification(self):
        """Verify that a single-gesture preset signature enrolls with 3 attempts and verifies with MATCH."""
        enroll_resp = self.client.post(
            "/api/visual-gesture/template",
            json={
                "username": "sec_alice",
                "signature_name": "Alice Single Blink Preset",
                "sequence": ["DOUBLE_BLINK"],
                "mode": "preset",
                "enrollment_attempts": [
                    {"tokens": ["DOUBLE_BLINK"], "timestamps": [1000.0]},
                    {"tokens": ["DOUBLE_BLINK"], "timestamps": [2000.0]},
                    {"tokens": ["DOUBLE_BLINK"], "timestamps": [3000.0]}
                ]
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(enroll_resp.status_code, 200)
        template_data = enroll_resp.json()["template"]
        t_id = template_data["id"]
        self.assertEqual(template_data["sequence"], ["DOUBLE_BLINK"])

        # Verify against this single-gesture preset template
        verify_resp = self.client.post(
            "/api/visual-gesture/verify",
            json={
                "username": "sec_alice",
                "template_id": t_id,
                "tokens": ["DOUBLE_BLINK"],
                "timestamps": [1500.0]
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(verify_resp.status_code, 200)
        v_data = verify_resp.json()
        self.assertEqual(v_data["result"], "MATCH")
        self.assertTrue(v_data["token_match"])

    def test_26_preset_mode_rejects_multi_token_sequence(self):
        """Preset enrollment must reject sequences with > 1 gesture."""
        resp = self.client.post(
            "/api/visual-gesture/template",
            json={
                "username": "sec_alice",
                "signature_name": "Illegal Multi Preset",
                "sequence": ["DOUBLE_BLINK", "OPEN_PALM"],
                "mode": "preset",
                "enrollment_attempts": [
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [1000.0, 1800.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [2000.0, 2800.0]},
                    {"tokens": ["DOUBLE_BLINK", "OPEN_PALM"], "timestamps": [3000.0, 3800.0]}
                ]
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Preset signatures must contain exactly one gesture", resp.json()["detail"])

    def test_27_custom_mode_rejects_single_token_sequence(self):
        """Custom enrollment must reject sequences with < 2 gestures."""
        resp = self.client.post(
            "/api/visual-gesture/template",
            json={
                "username": "sec_alice",
                "signature_name": "Illegal Short Custom",
                "sequence": ["OPEN_PALM"],
                "mode": "custom",
                "enrollment_attempts": [
                    {"tokens": ["OPEN_PALM"], "timestamps": [1000.0]},
                    {"tokens": ["OPEN_PALM"], "timestamps": [2000.0]},
                    {"tokens": ["OPEN_PALM"], "timestamps": [3000.0]}
                ]
            },
            headers={"X-User-Identity": "sec_alice"}
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Custom gesture sequence must contain at least 2 gestures", resp.json()["detail"])

    def test_28_presets_endpoint_returns_four_individual_gestures(self):
        """Verify GET /api/visual-gesture/presets returns the 4 required individual gestures."""
        resp = self.client.get("/api/visual-gesture/presets")
        self.assertEqual(resp.status_code, 200)
        presets = resp.json()["presets"]
        self.assertEqual(len(presets), 4)
        expected_ids = {"preset_double_blink", "preset_triple_blink", "preset_open_palm", "preset_index_finger_raised"}
        actual_ids = {p["id"] for p in presets}
        self.assertEqual(actual_ids, expected_ids)
        for p in presets:
            self.assertEqual(len(p["sequence"]), 1)
            self.assertIn(p["gesture"], ["DOUBLE_BLINK", "TRIPLE_BLINK", "OPEN_PALM", "INDEX_FINGER_RAISED"])


if __name__ == "__main__":
    unittest.main()
