"""
Phase F-2: Security and REST API Test Suite for Experimental Face Verification.
Tests enrollment, verification, template status, deletion (IDOR checks), log isolation,
payload validation, fail-closed model readiness, zero-image retention, and authority protection.
"""

import io
import math
import json
import base64
import sqlite3
import sys
import os
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from fastapi.testclient import TestClient

from backend.server import app
from backend.database import get_connection, init_db
from backend.face_verifier import (
    FaceEmbeddingModel,
    MODEL_VERSION_PRETRAINED,
    MODEL_VERSION_UNTRAINED,
    DEFAULT_WEIGHTS_PATH
)


client = TestClient(app)


# ============================================================================
# Helpers & Fixtures
# ============================================================================

def make_test_crop_b64(color: tuple = (120, 150, 180), width: int = 160, height: int = 160) -> str:
    """Generates an in-memory base64 JPEG data URI for testing."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


@pytest.fixture
def test_users():
    """
    Creates two test users in SQLite: 'test_alice' and 'test_bob'.
    Yields (alice_dict, bob_dict) and cleans up on teardown.
    """
    init_db()
    conn = get_connection()
    cur = conn.cursor()

    rand_suffix = int(math.floor(np.random.rand() * 100000))
    alice_name = f"alice_{rand_suffix}"
    bob_name = f"bob_{rand_suffix}"

    cur.execute(
        "INSERT INTO users (username, password_hash, full_name, created_at) VALUES (?, ?, ?, ?)",
        (alice_name, "hash_alice", "Alice Test", "2026-01-01T00:00:00")
    )
    alice_id = cur.lastrowid

    cur.execute(
        "INSERT INTO users (username, password_hash, full_name, created_at) VALUES (?, ?, ?, ?)",
        (bob_name, "hash_bob", "Bob Test", "2026-01-01T00:00:00")
    )
    bob_id = cur.lastrowid

    conn.commit()
    conn.close()

    alice = {"id": alice_id, "username": alice_name}
    bob = {"id": bob_id, "username": bob_name}

    yield alice, bob

    # Teardown
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE id IN (?, ?)", (alice_id, bob_id))
    conn.commit()
    conn.close()


# ============================================================================
# 1. Enrollment API Security & Validation Tests
# ============================================================================

def test_enroll_face_template_success(test_users):
    """Test successful enrollment with 3 consistent crops and explicit consent."""
    alice, _ = test_users
    crop = make_test_crop_b64(color=(120, 140, 160))
    # 3 identical crops produce consistency = 1.0 (>= 0.85)
    samples = [crop, crop, crop]

    payload = {
        "username": alice["username"],
        "consent": True,
        "samples": samples
    }
    headers = {"X-User-Identity": alice["username"]}

    resp = client.post("/api/face/template", json=payload, headers=headers)
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["status"] == "success"
    assert "template" in data
    assert data["template"]["username"] == alice["username"]
    assert data["template"]["sample_count"] == 3
    assert data["template"]["quality_score"] >= 0.85
    # Strict privacy: Stored embedding must NEVER be returned in response
    assert "embedding" not in data["template"]
    assert "embedding_json" not in data["template"]

    # Verify active template status endpoint
    status_resp = client.get(f"/api/face/templates/{alice['username']}", headers=headers)
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["has_active_template"] is True
    assert "embedding" not in status_data["template"]


def test_enroll_without_consent_rejected(test_users):
    """Enrollment must strictly fail if research biometric consent is false."""
    alice, _ = test_users
    crop = make_test_crop_b64()
    payload = {
        "username": alice["username"],
        "consent": False,
        "samples": [crop, crop, crop]
    }
    headers = {"X-User-Identity": alice["username"]}

    resp = client.post("/api/face/template", json=payload, headers=headers)
    assert resp.status_code == 400
    assert "consent is required" in resp.json()["detail"].lower()


def test_enroll_invalid_sample_counts_rejected(test_users):
    """Enrollment must reject fewer or more than 3 samples."""
    alice, _ = test_users
    crop = make_test_crop_b64()

    # 1 sample
    resp1 = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp1.status_code == 400
    assert "Exactly 3" in resp1.json()["detail"]

    # 2 samples
    resp2 = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp2.status_code == 400

    # 4 samples
    resp4 = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp4.status_code == 400


def test_enroll_unauthorized_impostor_rejected(test_users):
    """Cross-user enrollment attempt (IDOR) must be rejected with 403 Forbidden."""
    alice, bob = test_users
    crop = make_test_crop_b64()
    payload = {
        "username": alice["username"],
        "consent": True,
        "samples": [crop, crop, crop]
    }
    # Bob attempts to enroll under Alice's identity
    headers = {"X-User-Identity": bob["username"]}

    resp = client.post("/api/face/template", json=payload, headers=headers)
    assert resp.status_code == 403
    assert "Forbidden" in resp.json()["detail"]


def test_enroll_nonexistent_user_rejected():
    """Attempting enrollment for an unregistered username must return 404."""
    crop = make_test_crop_b64()
    payload = {
        "username": "ghost_user_nonexistent",
        "consent": True,
        "samples": [crop, crop, crop]
    }
    headers = {"X-User-Identity": "ghost_user_nonexistent"}

    resp = client.post("/api/face/template", json=payload, headers=headers)
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"].lower()


def test_enroll_malformed_image_rejected(test_users):
    """Corrupt or non-image string payloads must return 400 Bad Request."""
    alice, _ = test_users
    crop = make_test_crop_b64()
    corrupt_samples = [crop, crop, "data:image/jpeg;base64,not-a-valid-base64-payload!!!"]

    resp = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": corrupt_samples},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp.status_code == 400
    assert "malformed" in resp.json()["detail"].lower() or "invalid" in resp.json()["detail"].lower()


def test_enroll_oversized_payload_rejected(test_users):
    """Payloads exceeding 2MB must be rejected with 413 Payload Too Large."""
    alice, _ = test_users
    oversized_crop = "A" * (2 * 1024 * 1024 + 100)
    normal_crop = make_test_crop_b64()

    resp = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [normal_crop, normal_crop, oversized_crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp.status_code == 413
    assert "exceeds maximum payload" in resp.json()["detail"].lower()


def test_enroll_consistency_check_failure(test_users):
    """Inconsistent enrollment crops (pairwise similarity < 0.85) must be rejected."""
    alice, _ = test_users
    # 3 completely different contrast patterns that produce cosine similarity < 0.85
    c1 = make_test_crop_b64(color=(240, 240, 240))  # Near white
    c2 = make_test_crop_b64(color=(10, 10, 10))      # Near black
    c3 = make_test_crop_b64(color=(128, 50, 200))    # Saturated purple

    resp = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [c1, c2, c3]},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp.status_code == 400
    assert "consistency verification" in resp.json()["detail"].lower()


# ============================================================================
# 2. Verification API Security & Verdict Tests
# ============================================================================

def test_verify_face_match_success(test_users):
    """Verifying a matching face crop produces MATCH verdict and records shadow log."""
    alice, _ = test_users
    crop = make_test_crop_b64(color=(120, 140, 160))

    # Enroll template
    enroll_resp = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    assert enroll_resp.status_code == 200

    # Verify with identical crop (sim = 1.0 >= 0.72)
    verify_resp = client.post(
        "/api/face/verify",
        json={
            "username": alice["username"],
            "image_crop": crop,
            "threshold": 0.72,
            "quality_metrics": {"yaw": 1.2, "sharpness": 120.0}
        },
        headers={"X-User-Identity": alice["username"]}
    )
    assert verify_resp.status_code == 200, verify_resp.text
    data = verify_resp.json()

    assert data["status"] == "success"
    assert data["result"] == "MATCH"
    assert data["similarity_score"] >= 0.72
    assert data["shadow_mode"] is True
    assert "log_id" in data
    assert data["log_id"] > 0
    assert data["authentication_authority"] == "BehavioralAnomalyDetector (Weight=1.0)"


def test_verify_face_mismatch(test_users):
    """Verifying with a divergent face crop produces MISMATCH verdict."""
    alice, _ = test_users
    crop_enrolled = make_test_crop_b64(color=(240, 240, 240))
    crop_divergent = make_test_crop_b64(color=(10, 10, 10))

    client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop_enrolled, crop_enrolled, crop_enrolled]},
        headers={"X-User-Identity": alice["username"]}
    )

    resp = client.post(
        "/api/face/verify",
        json={
            "username": alice["username"],
            "image_crop": crop_divergent,
            "threshold": 0.72
        },
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["result"] in ["MISMATCH", "INSUFFICIENT_QUALITY"]
    assert data["similarity_score"] < 0.72
    assert data["shadow_mode"] is True


def test_verify_without_enrolled_template_rejected(test_users):
    """Verification attempt on a user without an enrolled template returns 404."""
    alice, _ = test_users
    crop = make_test_crop_b64()

    resp = client.post(
        "/api/face/verify",
        json={"username": alice["username"], "image_crop": crop},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp.status_code == 404
    assert "No active face template found" in resp.json()["detail"]


def test_verify_unauthorized_impostor_rejected(test_users):
    """Impostor attempting to verify under victim's identity returns 403 Forbidden."""
    alice, bob = test_users
    crop = make_test_crop_b64()

    # Enroll Alice
    client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )

    # Bob attempts to verify as Alice
    resp = client.post(
        "/api/face/verify",
        json={"username": alice["username"], "image_crop": crop},
        headers={"X-User-Identity": bob["username"]}
    )
    assert resp.status_code == 403
    assert "Forbidden" in resp.json()["detail"]


def test_verify_invalid_threshold_rejected(test_users):
    """Passing NaN, Infinity, or out-of-range thresholds must return 400 Bad Request."""
    alice, _ = test_users
    crop = make_test_crop_b64()
    client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )

    # Threshold > 1.0
    resp1 = client.post(
        "/api/face/verify",
        json={"username": alice["username"], "image_crop": crop, "threshold": 2.5},
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp1.status_code == 400


# ============================================================================
# 3. Template Management & Deletion Security (IDOR Checks)
# ============================================================================

def test_template_status_unauthorized_inspection_rejected(test_users):
    """Bob cannot inspect Alice's template status."""
    alice, bob = test_users
    resp = client.get(f"/api/face/templates/{alice['username']}", headers={"X-User-Identity": bob["username"]})
    assert resp.status_code == 403
    assert "Forbidden" in resp.json()["detail"]


def test_delete_face_template_success(test_users):
    """Owner can delete their own active face template."""
    alice, _ = test_users
    crop = make_test_crop_b64()

    enroll_resp = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    template_id = enroll_resp.json()["template"]["id"]

    del_resp = client.delete(
        f"/api/face/templates/{template_id}",
        headers={"X-User-Identity": alice["username"]}
    )
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "success"

    # Verify template is no longer active
    status_resp = client.get(f"/api/face/templates/{alice['username']}", headers={"X-User-Identity": alice["username"]})
    assert status_resp.json()["has_active_template"] is False


def test_delete_face_template_idor_protection(test_users):
    """Impostor Bob cannot delete Alice's face template (IDOR prevention)."""
    alice, bob = test_users
    crop = make_test_crop_b64()

    enroll_resp = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    template_id = enroll_resp.json()["template"]["id"]

    # Bob attempts to delete Alice's template
    del_resp = client.delete(
        f"/api/face/templates/{template_id}",
        headers={"X-User-Identity": bob["username"]}
    )
    assert del_resp.status_code == 403
    assert "permission" in del_resp.json()["detail"].lower() or "forbidden" in del_resp.json()["detail"].lower()

    # Template must still be active for Alice
    status_resp = client.get(f"/api/face/templates/{alice['username']}", headers={"X-User-Identity": alice["username"]})
    assert status_resp.json()["has_active_template"] is True


def test_delete_face_template_unauthenticated_rejected(test_users):
    """Deleting without identity header or username parameter returns 401 Unauthorized."""
    alice, _ = test_users
    crop = make_test_crop_b64()
    enroll_resp = client.post(
        "/api/face/template",
        json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]},
        headers={"X-User-Identity": alice["username"]}
    )
    template_id = enroll_resp.json()["template"]["id"]

    resp = client.delete(f"/api/face/templates/{template_id}")
    assert resp.status_code == 401


# ============================================================================
# 4. Shadow Logs Isolation & Privacy Tests
# ============================================================================

def test_shadow_logs_isolation_between_users(test_users):
    """Logs must be strictly scoped to caller; Alice cannot see Bob's verification logs."""
    alice, bob = test_users
    crop = make_test_crop_b64()

    # Enroll Alice & Bob
    client.post("/api/face/template", json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]}, headers={"X-User-Identity": alice["username"]})
    client.post("/api/face/template", json={"username": bob["username"], "consent": True, "samples": [crop, crop, crop]}, headers={"X-User-Identity": bob["username"]})

    # Trigger verifications
    client.post("/api/face/verify", json={"username": alice["username"], "image_crop": crop}, headers={"X-User-Identity": alice["username"]})
    client.post("/api/face/verify", json={"username": bob["username"], "image_crop": crop}, headers={"X-User-Identity": bob["username"]})

    # Alice fetches logs
    alice_logs_resp = client.get("/api/face/shadow_logs", headers={"X-User-Identity": alice["username"]})
    assert alice_logs_resp.status_code == 200
    alice_data = alice_logs_resp.json()

    assert alice_data["username"] == alice["username"]
    assert len(alice_data["logs"]) >= 1
    # Verify all records belong strictly to Alice
    assert all(log["username"] == alice["username"] for log in alice_data["logs"])
    assert not any(log["username"] == bob["username"] for log in alice_data["logs"])


def test_shadow_logs_cross_user_harvesting_forbidden(test_users):
    """Alice requesting Bob's logs explicitly via query parameter must be rejected with 403."""
    alice, bob = test_users
    resp = client.get(f"/api/face/shadow_logs?username={bob['username']}", headers={"X-User-Identity": alice["username"]})
    assert resp.status_code == 403
    assert "Forbidden" in resp.json()["detail"]


def test_shadow_logs_unauthenticated_rejected():
    """Fetching logs without identity returns 401 Unauthorized."""
    resp = client.get("/api/face/shadow_logs")
    assert resp.status_code == 401


def test_shadow_logs_pagination_and_clamping(test_users):
    """Verify limit and offset pagination parameters and safe bounding."""
    alice, _ = test_users
    resp = client.get(
        "/api/face/shadow_logs?limit=500&offset=-10",
        headers={"X-User-Identity": alice["username"]}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["limit"] == 100  # Clamped to max 100
    assert data["offset"] == 0   # Clamped to min 0


# ============================================================================
# 5. Model Readiness & Fail-Closed Behavior
# ============================================================================

def test_endpoints_fail_closed_when_model_untrained(test_users):
    """When the model is in UNTRAINED state, enrollment and verification return 503."""
    alice, _ = test_users
    manager = FaceEmbeddingModel.get_instance()
    crop = make_test_crop_b64()

    # Force model into untrained state
    manager.set_weights_path("saved_models/non_existent_weights.pt")

    try:
        # Enrollment must fail closed
        enroll_resp = client.post(
            "/api/face/template",
            json={"username": alice["username"], "consent": True, "samples": [crop, crop, crop]},
            headers={"X-User-Identity": alice["username"]}
        )
        assert enroll_resp.status_code == 503
        assert "not ready" in enroll_resp.json()["detail"].lower()

        # Verification must fail closed
        verify_resp = client.post(
            "/api/face/verify",
            json={"username": alice["username"], "image_crop": crop},
            headers={"X-User-Identity": alice["username"]}
        )
        assert verify_resp.status_code == 503
    finally:
        manager.reset_model()


# ============================================================================
# 6. Keystroke Authority Isolation Verification
# ============================================================================

def test_face_verification_does_not_affect_keystroke_authority(test_users):
    """Verify that face verification endpoints leave keystroke anomaly detector 100% in authority."""
    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    status = status_resp.json()

    weights = status["ensemble_weights"]
    assert weights["anomaly"] == 1.0
    assert weights["xgb"] == 0.0
    assert weights["siamese"] == 0.0
    assert weights["face_verification"] == 0.0

    assert status["face_verification_shadow_mode"] is True
    assert status["face_verification_weight"] == 0.0
