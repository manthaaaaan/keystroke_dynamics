"""
Phase F-3.1 Remediation Contract & Security Invariant Tests
Verifies that all API endpoint schemas strictly conform to the client expectations
for template nesting, verification result fields, shadow log pagination totals,
invalid ID handling, and absolute authority isolation.
"""

import pytest
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
import numpy as np
from fastapi.testclient import TestClient

from backend.server import app
from backend.database import init_db
from backend.authentication_engine import AuthenticationEngine


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def _generate_synthetic_crop_data_uri(color=(120, 120, 120)):
    import base64
    img = Image.new("RGB", (160, 160), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def test_face_api_contracts_and_remediation_keys(client):
    """
    Validates that:
    1. POST /api/face/template returns nested 'template' with 'id', 'sample_count', 'quality_score' (HIGH-02).
    2. GET /api/face/templates/{username} returns nested 'template' with 'id', 'model_version', 'sample_count' (HIGH-01).
    3. POST /api/face/verify returns 'result' ('MATCH', 'MISMATCH', 'INSUFFICIENT_QUALITY') (CRIT-01).
    4. GET /api/face/shadow_logs returns 'total', 'limit', 'offset', and logs with 'result' (MED-01, MED-02).
    5. DELETE /api/face/templates/{template_id} rejects invalid/missing IDs (HIGH-01).
    6. System status guarantees zero authority weights (Invariant).
    """
    # 1. Register test user
    engine = AuthenticationEngine()
    engine.register_user("carol_contract", "testpass123", "Carol Contract")

    # 2. Test Template Enrollment Response Contract
    crop = _generate_synthetic_crop_data_uri()
    enroll_payload = {
        "username": "carol_contract",
        "consent": True,
        "samples": [crop, crop, crop]
    }
    res_enroll = client.post(
        "/api/face/template",
        json=enroll_payload,
        headers={"X-User-Identity": "carol_contract"}
    )
    assert res_enroll.status_code == 200, res_enroll.text
    data_enroll = res_enroll.json()

    assert "template" in data_enroll, "Backend must return nested 'template' object (HIGH-02)"
    tmpl = data_enroll["template"]
    assert "id" in tmpl and isinstance(tmpl["id"], int), "Template ID must be an integer"
    assert "sample_count" in tmpl and tmpl["sample_count"] == 3
    assert "quality_score" in tmpl and isinstance(tmpl["quality_score"], (int, float))
    template_id = tmpl["id"]

    # 3. Test Template Status Response Contract (HIGH-01)
    res_status = client.get(
        "/api/face/templates/carol_contract",
        headers={"X-User-Identity": "carol_contract"}
    )
    assert res_status.status_code == 200
    data_status = res_status.json()
    assert data_status["has_active_template"] is True
    assert "template" in data_status, "Backend must return nested 'template' object (HIGH-01)"
    tmpl_status = data_status["template"]
    assert tmpl_status["id"] == template_id
    assert tmpl_status["sample_count"] == 3
    assert "model_version" in tmpl_status

    # 4. Test Verification Response Contract (CRIT-01)
    verify_payload = {
        "username": "carol_contract",
        "image_crop": crop,
        "threshold": 0.72,
        "quality_metrics": {"brightness": 120.0, "width": 160, "height": 160}
    }
    res_verify = client.post(
        "/api/face/verify",
        json=verify_payload,
        headers={"X-User-Identity": "carol_contract"}
    )
    assert res_verify.status_code == 200
    data_verify = res_verify.json()
    assert "result" in data_verify, "Backend must return 'result' field (CRIT-01)"
    assert data_verify["result"] in ["MATCH", "MISMATCH", "INSUFFICIENT_QUALITY"]
    assert "similarity_score" in data_verify
    assert "threshold" in data_verify
    assert "execution_time_ms" in data_verify
    assert "explanation" in data_verify

    # 5. Test Shadow Logs Response Contract (MED-01, MED-02)
    res_logs = client.get(
        "/api/face/shadow_logs?limit=10&offset=0",
        headers={"X-User-Identity": "carol_contract"}
    )
    assert res_logs.status_code == 200
    data_logs = res_logs.json()
    assert "total" in data_logs, "Backend must return 'total' field for pagination (MED-01)"
    assert data_logs["total"] >= 1
    assert "logs" in data_logs
    assert len(data_logs["logs"]) >= 1
    first_log = data_logs["logs"][0]
    assert "result" in first_log, "Log record must have 'result' field (MED-02)"
    assert first_log["result"] in ["MATCH", "MISMATCH", "INSUFFICIENT_QUALITY"]
    assert "quality_metrics" in first_log

    # 6. Test Template Deletion with Valid and Invalid IDs (HIGH-01)
    # Reject 404 on nonexistent ID
    res_del_nonexistent = client.delete(
        "/api/face/templates/999999",
        headers={"X-User-Identity": "carol_contract"}
    )
    assert res_del_nonexistent.status_code == 404

    # Successfully delete existing template
    res_del = client.delete(
        f"/api/face/templates/{template_id}",
        headers={"X-User-Identity": "carol_contract"}
    )
    assert res_del.status_code == 200
    assert res_del.json()["status"] == "success"

    # Template status after deletion should show has_active_template = False
    res_status_after = client.get(
        "/api/face/templates/carol_contract",
        headers={"X-User-Identity": "carol_contract"}
    )
    assert res_status_after.status_code == 200
    assert res_status_after.json()["has_active_template"] is False

    # 7. Security Invariant Check: Authority weights
    res_sys = client.get("/api/status")
    assert res_sys.status_code == 200
    sys_data = res_sys.json()
    weights = sys_data["ensemble_weights"]
    assert weights["anomaly"] == 1.0, "Anomaly detector must remain 100% sole authority"
    assert weights["face_verification"] == 0.0, "Face verification weight must be locked to 0.0"
    assert weights["visual_gesture"] == 0.0, "Visual gesture weight must be locked to 0.0"
    assert weights["xgb"] == 0.0, "XGBoost weight must be 0.0"
    assert weights["siamese"] == 0.0, "Siamese weight must be 0.0"
    assert sys_data["face_verification_shadow_mode"] is True
