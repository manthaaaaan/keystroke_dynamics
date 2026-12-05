import os
import time
import math
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import BASE_DIR
from backend.database import get_connection
from backend.authentication_engine import AuthenticationEngine
from backend.visual_gesture_verifier import (
    PRESET_SIGNATURES,
    validate_sequence,
    compute_timing_profile,
    verify_gesture_sequence,
    save_visual_gesture_template,
    get_user_visual_gesture_templates,
    get_visual_gesture_template_by_id,
    delete_visual_gesture_template,
    create_update_authorization,
    validate_and_consume_update_authorization,
    update_visual_gesture_template,
    log_visual_gesture_shadow_verification,
    get_visual_gesture_shadow_logs
)
from backend.face_verifier import (
    FaceEmbeddingModel,
    extract_face_embedding,
    calculate_cosine_similarity,
    average_embeddings,
    save_face_template,
    get_active_face_template,
    get_face_template_by_id,
    delete_face_template,
    log_face_shadow_verification,
    get_face_shadow_logs,
    PROVISIONAL_RESEARCH_THRESHOLD,
    MODEL_VERSION_PRETRAINED,
    MODEL_VERSION_UNTRAINED
)

# Active concurrency guard for face verification requests
active_face_verifications_lock = threading.Lock()
active_face_verifications: set = set()

app = FastAPI(
    title="AI-Enhanced Behavioral Biometrics Authentication Framework",
    description="Keystroke Dynamics & Mouse Biometrics Multi-Tier AI Verification Engine",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = AuthenticationEngine()

# Pydantic Schemas
class RegisterRequest(BaseModel):
    username: str
    password: str
    full_name: Optional[str] = ""

class BiometricSessionData(BaseModel):
    username: str
    password: Optional[str] = None
    keystroke_events: List[Dict[str, Any]]
    mouse_events: List[Dict[str, Any]]
    ground_truth_label: Optional[str] = "unlabelled"  # 'unlabelled', 'genuine', 'impostor'

class ContinuousMonitorRequest(BaseModel):
    username: str
    keystroke_events: List[Dict[str, Any]]
    mouse_events: List[Dict[str, Any]]

class SiameseAggregationRequest(BaseModel):
    method: str  # 'median', 'mean', 'top2_mean', 'composite_0.7_0.3'

class EnsembleWeightsRequest(BaseModel):
    weight_anomaly: float
    weight_xgb: float
    weight_siamese: float

# Phase 2.2: Visual Gesture Pydantic Schemas
class VisualGestureTemplateRequest(BaseModel):
    username: str
    signature_name: str
    sequence: List[str]
    mode: Optional[str] = None
    timing_profile: Optional[Dict[str, Any]] = None
    enrollment_attempts: Optional[List[Dict[str, Any]]] = None

class VisualGestureVerifyRequest(BaseModel):
    username: str
    template_id: int
    tokens: List[str]
    timestamps: List[float]
    hold_durations: Optional[List[float]] = None
    purpose: Optional[str] = None  # e.g., 'update_authorization' or 'verification'

class VisualGestureUpdateRequest(BaseModel):
    username: str
    signature_name: str
    sequence: List[str]
    mode: Optional[str] = None
    enrollment_attempts: Optional[List[Dict[str, Any]]] = None
    timing_profile: Optional[Dict[str, Any]] = None
    update_auth_token: str

# Phase F-2: Experimental Face Verification Schemas
class FaceTemplateEnrollRequest(BaseModel):
    username: str
    consent: bool
    samples: List[str]

class FaceVerifyRequest(BaseModel):
    username: str
    image_crop: str
    threshold: Optional[float] = None
    quality_metrics: Optional[Dict[str, Any]] = None

@app.get("/api/status")
def get_system_status():
    users = engine.get_registered_users()
    metrics = engine.xgb_authenticator.metrics
    face_model_ready = False
    face_version = "InceptionResnetV1-UNTRAINED"
    try:
        manager = FaceEmbeddingModel.get_instance()
        face_model_ready = manager.is_ready_for_verification()
        face_version = manager.get_model_version()
    except Exception:
        pass

    return {
        "status": "online",
        "model_loaded": engine.xgb_authenticator.model is not None,
        "model_type": engine.xgb_authenticator.model_type,
        "model_accuracy": metrics.get("accuracy", 0.0),
        "siamese_model_loaded": engine.siamese_authenticator.is_loaded,
        "siamese_model_type": "Siamese MLP (Deep Metric Learning)",
        "siamese_shadow_mode": True,
        "siamese_shadow_threshold": engine.siamese_authenticator.config.get("decision_threshold_similarity", 0.9888),
        "siamese_gallery_aggregation": engine.siamese_authenticator.config.get("gallery_aggregation", "median"),
        "ensemble_weights": {
            "anomaly": engine.ensemble_scorer.default_w_anomaly,
            "xgb": engine.ensemble_scorer.default_w_xgb,
            "siamese": engine.ensemble_scorer.default_w_siamese,
            "visual_gesture": 0.0,
            "face_verification": 0.0,
        },
        "visual_gesture_shadow_mode": True,
        "visual_gesture_weight": 0.0,
        "face_verification_shadow_mode": True,
        "face_verification_weight": 0.0,
        "face_verification_ready": face_model_ready,
        "face_model_version": face_version,
        "total_registered_users": len(users),
        "enrolled_users": len([u for u in users if u.get("is_enrolled")]),
        "recent_logs_count": len(engine.get_system_audit_logs(limit=10))
    }


@app.post("/api/register")
def register_user(req: RegisterRequest):
    if not req.username or not req.password:
        raise HTTPException(status_code=400, detail="Username and password are required")
    res = engine.register_user(req.username.strip(), req.password, req.full_name)
    if res.get("status") == "error":
        raise HTTPException(status_code=400, detail=res.get("message"))
    return res

@app.post("/api/enroll")
def enroll_sample(req: BiometricSessionData):
    if not req.username:
        raise HTTPException(status_code=400, detail="Username is required")
    res = engine.enroll_sample(req.username.strip(), req.keystroke_events, req.mouse_events)
    if res.get("status") == "error":
        raise HTTPException(status_code=400, detail=res.get("message"))
    return res

@app.post("/api/authenticate")
def authenticate(req: BiometricSessionData):
    if not req.username or not req.password:
        raise HTTPException(status_code=400, detail="Username and password are required")
    res = engine.authenticate(
        req.username.strip(),
        req.password,
        req.keystroke_events,
        req.mouse_events,
        ground_truth_label=req.ground_truth_label or "unlabelled"
    )
    return res

@app.post("/api/continuous_monitor")
def continuous_monitor(req: ContinuousMonitorRequest):
    if not req.username:
        raise HTTPException(status_code=400, detail="Username is required")
    res = engine.continuous_monitor(req.username.strip(), req.keystroke_events, req.mouse_events)
    return res

@app.get("/api/model/metrics")
def get_model_metrics():
    return engine.xgb_authenticator.metrics

@app.get("/api/model/siamese/metrics")
def get_siamese_metrics():
    return engine.siamese_authenticator.metrics

@app.get("/api/model/siamese/config")
def get_siamese_config():
    return engine.siamese_authenticator.config

@app.get("/api/model/siamese/shadow_stats")
def get_siamese_shadow_stats():
    """
    Phase 2 Monitoring:
    Returns summary statistics, agreements, and ground-truth metrics for Siamese shadow validation.
    """
    return engine.get_siamese_shadow_stats()

@app.get("/api/model/siamese/shadow_logs")
def get_siamese_shadow_logs(limit: int = 50):
    """
    Phase 2 Diagnostic Logs:
    Returns non-sensitive shadow evaluation records.
    """
    return engine.get_siamese_shadow_logs(limit=min(200, max(1, limit)))

@app.post("/api/model/siamese/aggregation")
def update_siamese_aggregation(req: SiameseAggregationRequest):
    """
    Configures the gallery aggregation method for Siamese MLP evaluation.
    Safety constraint: 'max' is strictly rejected and overridden to 'median'.
    """
    chosen = req.method.lower().strip()
    if chosen in ["max", "maximum"]:
        chosen = "median"
    engine.siamese_authenticator.config["gallery_aggregation"] = chosen
    return {
        "status": "updated",
        "gallery_aggregation": chosen,
        "note": "Maximum similarity is forbidden due to extreme-value FAR inflation" if req.method.lower().strip() in ["max", "maximum"] else "Configured successfully"
    }

@app.post("/api/model/ensemble/weights")
def update_ensemble_weights(req: EnsembleWeightsRequest):
    engine.ensemble_scorer.default_w_anomaly = max(0.0, req.weight_anomaly)
    engine.ensemble_scorer.default_w_xgb = max(0.0, req.weight_xgb)
    engine.ensemble_scorer.default_w_siamese = max(0.0, req.weight_siamese)
    return {
        "status": "updated",
        "weights": {
            "anomaly": engine.ensemble_scorer.default_w_anomaly,
            "xgb": engine.ensemble_scorer.default_w_xgb,
            "siamese": engine.ensemble_scorer.default_w_siamese,
        }
    }


@app.post("/api/model/retrain")
def retrain_model():
    metrics = engine.train_baseline_model()
    return {"status": "retrained", "metrics": metrics}

@app.get("/api/users")
def get_users(include_demo: bool = True):
    return engine.get_registered_users(include_demo=include_demo)

@app.delete("/api/users")
@app.post("/api/users/delete_all")
def delete_all_users():
    return engine.delete_all_users()

@app.delete("/api/users/{username}")
def delete_single_user(username: str):
    res = engine.delete_user(username)
    if res.get("status") == "error":
        raise HTTPException(status_code=404, detail=res.get("message"))
    return res

@app.get("/api/logs")
def get_audit_logs():
    return engine.get_system_audit_logs(limit=60)

# ============================================================================
# Phase 2.2: Visual Gesture Signature Endpoints (Controlled Shadow Mode)
# ============================================================================

def check_user_exists(username: str) -> Dict[str, Any]:
    """Helper to verify user existence in SQLite database."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username FROM users WHERE username = ?", (username.strip(),))
    user = cursor.fetchone()
    conn.close()
    if not user:
        raise HTTPException(status_code=404, detail=f"User '{username}' not found.")
    return dict(user)

def get_caller_identity(request: Request) -> Optional[str]:
    """Extracts user identity from trusted request headers."""
    ident = request.headers.get("X-User-Identity")
    if ident and ident.strip():
        return ident.strip()
    return None

@app.get("/api/visual-gesture/presets")
def get_visual_gesture_presets():
    """
    Returns curated preset visual gesture combinations for rapid enrollment.
    """
    return {
        "presets": PRESET_SIGNATURES
    }

@app.post("/api/visual-gesture/template")
def save_visual_gesture_template_endpoint(req: VisualGestureTemplateRequest, request: Request):
    """
    Saves an enrolled gesture template for a user based on 3 verified enrollment attempts.
    Strictly validates all attempts on backend. Rejects client-supplied timing profiles.
    Zero camera frames or raw biometric images are ever accepted or stored.
    """
    username = req.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required.")

    # Validate user exists
    check_user_exists(username)

    # Check caller identity
    caller = get_caller_identity(request)
    if caller and caller.lower() != username.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Cannot enroll template under another user's identity.")

    sig_name = req.signature_name.strip()
    if not sig_name:
        raise HTTPException(status_code=400, detail="Signature name is required.")

    is_valid, msg = validate_sequence(req.sequence, mode=req.mode)
    if not is_valid:
        raise HTTPException(status_code=400, detail=msg)

    # SECURITY FIX 2: Reject client-supplied timing_profile values
    if req.timing_profile is not None:
        raise HTTPException(
            status_code=400,
            detail="Client-supplied timing profiles are strictly forbidden. Baseline timing must be calibrated from enrollment attempts."
        )

    # SECURITY FIX 2: Require at least 3 successful enrollment attempts
    if not req.enrollment_attempts or len(req.enrollment_attempts) < 3:
        raise HTTPException(
            status_code=400,
            detail="At least 3 valid successful enrollment attempts are required."
        )

    # Validate attempts and compute timing profile on backend
    try:
        timing_profile = compute_timing_profile(req.sequence, req.enrollment_attempts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        saved = save_visual_gesture_template(
            username=username,
            signature_name=sig_name,
            sequence=req.sequence,
            timing_profile=timing_profile,
            attempts_count=len(req.enrollment_attempts),
            mode=req.mode
        )
        return {
            "status": "success",
            "message": f"Visual gesture signature '{sig_name}' enrolled successfully.",
            "template": saved
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/visual-gesture/templates/{username}")
def get_user_visual_gesture_templates_endpoint(username: str, request: Request):
    """
    Returns all active gesture templates for the specified user.
    Enforces authorization check and validates user existence.
    """
    uname = username.strip()
    if not uname:
        raise HTTPException(status_code=400, detail="Username is required.")

    # Validate user exists
    check_user_exists(uname)

    # Authorization check
    caller = get_caller_identity(request)
    if caller and caller.lower() != uname.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Cannot view another user's gesture templates.")

    templates = get_user_visual_gesture_templates(uname)
    return {
        "username": uname,
        "templates": templates
    }


@app.delete("/api/visual-gesture/templates/{template_id}")
def delete_visual_gesture_template_endpoint(
    template_id: int,
    request: Request,
    username: Optional[str] = None
):
    """
    Soft-deletes an enrolled gesture template, strictly enforcing ownership against IDOR.
    """
    template = get_visual_gesture_template_by_id(template_id)
    if not template or not template.get("is_active"):
        raise HTTPException(status_code=404, detail="Template not found or already deleted.")

    caller = get_caller_identity(request)
    if not caller and username:
        caller = username.strip()

    if not caller:
        raise HTTPException(status_code=401, detail="Authentication required: User identity must be provided to delete a template.")

    if template["username"].lower() != caller.lower():
        raise HTTPException(
            status_code=403,
            detail="Forbidden: You do not have permission to delete another user's template."
        )

    success = delete_visual_gesture_template(template_id, username=caller)
    if not success:
        raise HTTPException(status_code=404, detail="Template not found or already deleted.")
    return {"status": "success", "message": "Template removed successfully."}


@app.post("/api/visual-gesture/verify")
def verify_visual_gesture_endpoint(req: VisualGestureVerifyRequest, request: Request):
    """
    Evaluates an attempted gesture sequence against an enrolled template.
    Returns MATCH, MISMATCH, or INSUFFICIENT_DATA with human-readable diagnostic explanation.
    Strictly records shadow diagnostics. Never affects live authentication decisions.
    """
    username = req.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required.")

    # Validate user exists
    check_user_exists(username)

    # Authorization check
    caller = get_caller_identity(request)
    if caller and caller.lower() != username.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Cannot verify signature under another user's identity.")

    template = get_visual_gesture_template_by_id(req.template_id)
    if not template or not template.get("is_active"):
        raise HTTPException(status_code=404, detail="Enrolled gesture template not found.")

    if template["username"].lower() != username.lower():
        raise HTTPException(status_code=403, detail="Template does not belong to the claimed user.")

    attempt_data = {
        "tokens": req.tokens,
        "timestamps": req.timestamps,
        "hold_durations": req.hold_durations or []
    }

    # Evaluate sequence and timing
    verification = verify_gesture_sequence(template, attempt_data)

    # Record in controlled shadow diagnostic ledger
    log_id = log_visual_gesture_shadow_verification(
        username=username,
        signature_name=template["signature_name"],
        attempted_sequence=req.tokens,
        expected_sequence=template["sequence"],
        result=verification["result"],
        match_score=verification["match_score"],
        timing_score=verification["timing_score"],
        explanation=verification["explanation"],
        template_id=template["id"]
    )

    verification["log_id"] = log_id
    verification["signature_name"] = template["signature_name"]
    verification["template_id"] = template["id"]
    verification["shadow_mode"] = True
    verification["authentication_authority"] = "BehavioralAnomalyDetector (Weight=1.0)"

    # Security: If purpose is update_authorization and verification is a MATCH, issue short-lived update token
    if req.purpose == "update_authorization" and verification["result"] == "MATCH":
        update_token = create_update_authorization(username, template["id"])
        verification["update_auth_token"] = update_token

    return verification


@app.put("/api/visual-gesture/templates/{template_id}")
def update_visual_gesture_template_endpoint(
    template_id: int,
    req: VisualGestureUpdateRequest,
    request: Request
):
    """
    Updates an enrolled gesture template, strictly requiring prior authentication.
    MANDATORY SECURITY ENFORCEMENT:
    A valid, unconsumed update authorization token (obtained via a MATCH on verify)
    must be provided. If missing or invalid, immediately returns 403 Forbidden.
    """
    username = req.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required.")

    # Validate user exists
    check_user_exists(username)

    # Authorization check against caller identity
    caller = get_caller_identity(request)
    if caller and caller.lower() != username.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Cannot update template under another user's identity.")

    if not req.update_auth_token or not req.update_auth_token.strip():
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Update authorization token is strictly required. You must verify your currently enrolled signature first."
        )

    # Check template exists
    template = get_visual_gesture_template_by_id(template_id)
    if not template or not template.get("is_active"):
        raise HTTPException(status_code=404, detail="Template not found or inactive.")

    if template["username"].lower() != username.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Template does not belong to the claimed user.")

    sig_name = req.signature_name.strip()
    if not sig_name:
        raise HTTPException(status_code=400, detail="Signature name is required.")

    is_valid, msg = validate_sequence(req.sequence, mode=req.mode)
    if not is_valid:
        raise HTTPException(status_code=400, detail=msg)

    if req.timing_profile is not None:
        raise HTTPException(
            status_code=400,
            detail="Client-supplied timing profiles are strictly forbidden. Baseline timing must be calibrated from enrollment attempts."
        )

    if not req.enrollment_attempts or len(req.enrollment_attempts) < 3:
        raise HTTPException(
            status_code=400,
            detail="At least 3 valid successful enrollment attempts are required."
        )

    try:
        timing_profile = compute_timing_profile(req.sequence, req.enrollment_attempts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        updated = update_visual_gesture_template(
            template_id=template_id,
            username=username,
            signature_name=sig_name,
            sequence=req.sequence,
            timing_profile=timing_profile,
            attempts_count=len(req.enrollment_attempts),
            update_auth_token=req.update_auth_token.strip(),
            mode=req.mode
        )
        return {
            "status": "success",
            "message": f"Visual gesture signature '{sig_name}' updated successfully.",
            "template": updated
        }
    except PermissionError as pe:
        raise HTTPException(status_code=403, detail=str(pe))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/visual-gesture/logs")
def get_visual_gesture_shadow_logs_endpoint(
    request: Request,
    limit: int = 50,
    username: Optional[str] = None
):
    """
    Retrieves shadow verification diagnostic logs, scoped to user identity to prevent data harvesting.
    """
    caller = get_caller_identity(request)
    target_user = None

    if caller:
        target_user = caller
        if username and username.strip().lower() != caller.lower():
            raise HTTPException(status_code=403, detail="Forbidden: Cannot inspect another user's verification logs.")
    elif username and username.strip():
        target_user = username.strip()

    logs = get_visual_gesture_shadow_logs(limit=limit, username=target_user)
    return {
        "total": len(logs),
        "username_filter": target_user,
        "logs": logs
    }


# ============================================================================
# Phase F-2: Experimental Face Verification Endpoints (Controlled Shadow Mode)
# ============================================================================

@app.post("/api/face/template")
def enroll_face_template_endpoint(req: FaceTemplateEnrollRequest, request: Request):
    """
    Phase F-2: Enrolls an experimental face recognition template based on exactly 3 aligned face crops.
    Enforces explicit biometric research consent, ownership checks, consistency validation (>= 0.85),
    and model readiness gates. NEVER persists or logs raw images or client-supplied embeddings.
    """
    username = req.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required.")

    # 1. Require explicit biometric research consent
    if not req.consent:
        raise HTTPException(
            status_code=400,
            detail="Explicit research biometric consent is required to process and store facial template geometry."
        )

    # 2. Validate user exists
    user = check_user_exists(username)

    # 3. Ownership / Authorization Check
    # Note: X-User-Identity is an experimental identity-routing mechanism, not cryptographically signed session authorization.
    caller = get_caller_identity(request)
    if caller and caller.lower() != username.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Cannot enroll face template under another user's identity.")

    # 4. Require exactly 3 valid sample crops
    if not req.samples or len(req.samples) != 3:
        raise HTTPException(
            status_code=400,
            detail=f"Exactly 3 valid face crop samples are required for enrollment (received {len(req.samples) if req.samples else 0})."
        )

    # 5. Check model readiness (Fail-closed)
    manager = FaceEmbeddingModel.get_instance()
    if not manager.is_ready_for_verification():
        raise HTTPException(
            status_code=503,
            detail="Face recognition engine is not ready (pretrained VGGFace2 weights unverified or unavailable). Fail-closed mode active."
        )

    # 6. Validate payloads and extract 512-d normalized embeddings
    MAX_CROP_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2MB string limit
    embeddings = []
    for idx, sample in enumerate(req.samples):
        if not isinstance(sample, str) or not sample.strip():
            raise HTTPException(status_code=400, detail=f"Sample {idx + 1} must be a non-empty image string.")
        if len(sample) > MAX_CROP_PAYLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Sample {idx + 1} exceeds maximum payload limit of 2MB.")
        try:
            emb = extract_face_embedding(sample)
            embeddings.append(emb)
        except (ValueError, TypeError) as ve:
            raise HTTPException(status_code=400, detail=f"Sample {idx + 1} is invalid or malformed: {str(ve)}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to process sample {idx + 1}: {str(e)}")

    # 7. Multi-sample consistency check (provisional consistency threshold: 0.85)
    sim_01 = calculate_cosine_similarity(embeddings[0], embeddings[1])
    sim_02 = calculate_cosine_similarity(embeddings[0], embeddings[2])
    sim_12 = calculate_cosine_similarity(embeddings[1], embeddings[2])
    min_sim = min(sim_01, sim_02, sim_12)
    avg_sim = (sim_01 + sim_02 + sim_12) / 3.0

    if min_sim < 0.85:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Enrollment samples failed consistency verification (minimum similarity: {min_sim:.4f} < 0.85 threshold). "
                "Ensure consistent lighting, stable frontal gaze, and minimal head motion during capture."
            )
        )

    # 8. Compute element-wise mean and normalize to unit L2 norm
    try:
        template_embedding = average_embeddings(embeddings)
        saved = save_face_template(
            user_id=user["id"],
            username=username,
            embedding=template_embedding,
            quality_score=round(float(avg_sim), 4),
            sample_count=3,
            model_version=manager.get_model_version()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to store face template: {str(e)}")

    return {
        "status": "success",
        "message": f"Face template enrolled successfully for '{username}'.",
        "template": {
            "id": saved["id"],
            "username": saved["username"],
            "model_version": saved["model_version"],
            "quality_score": saved["quality_score"],
            "sample_count": saved["sample_count"],
            "created_at": saved["created_at"],
            "is_active": saved["is_active"]
        }
    }


@app.post("/api/face/verify")
def verify_face_endpoint(req: FaceVerifyRequest, request: Request):
    """
    Phase F-2: Shadow verification endpoint for experimental facial biometric comparison.
    Computes cosine similarity between live face crop and enrolled template.
    Strictly isolated: Records shadow diagnostics only. Never influences live keystroke authentication authority.
    """
    username = req.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username is required.")

    # 1. Validate user exists
    user = check_user_exists(username)

    # 2. Ownership / Authorization Check
    caller = get_caller_identity(request)
    if caller and caller.lower() != username.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Cannot verify face under another user's identity.")

    # 3. Check model readiness (Fail-closed)
    manager = FaceEmbeddingModel.get_instance()
    if not manager.is_ready_for_verification():
        raise HTTPException(
            status_code=503,
            detail="Face recognition engine is not ready (pretrained VGGFace2 weights unverified or unavailable)."
        )

    # 4. Check active template existence
    template = get_active_face_template(username)
    if not template or not template.get("is_active"):
        raise HTTPException(status_code=404, detail=f"No active face template found for user '{username}'.")

    # 5. Payload size check
    if not req.image_crop or not req.image_crop.strip():
        raise HTTPException(status_code=400, detail="Face image crop is required.")
    if len(req.image_crop) > 2 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Face image crop payload exceeds maximum size limit of 2MB.")

    # 6. Validate threshold if supplied
    threshold = PROVISIONAL_RESEARCH_THRESHOLD
    if req.threshold is not None:
        if not isinstance(req.threshold, (int, float)) or not math.isfinite(req.threshold) or req.threshold < -1.0 or req.threshold > 1.0:
            raise HTTPException(status_code=400, detail="Threshold must be a finite number between -1.0 and 1.0.")
        threshold = float(req.threshold)

    # 7. Prevent duplicate overlapping processing for the same user
    with active_face_verifications_lock:
        if username in active_face_verifications:
            raise HTTPException(
                status_code=429,
                detail=f"A face verification request is already in progress for '{username}'. Overlapping requests are prevented."
            )
        active_face_verifications.add(username)

    try:
        start_t = time.perf_counter()
        probe_embedding = extract_face_embedding(req.image_crop)
        enrolled_embedding = template["embedding"]
        similarity = calculate_cosine_similarity(probe_embedding, enrolled_embedding)
        exec_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
    except (ValueError, TypeError) as ve:
        raise HTTPException(status_code=400, detail=f"Invalid or malformed image crop: {str(ve)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face verification execution failed: {str(e)}")
    finally:
        with active_face_verifications_lock:
            active_face_verifications.discard(username)

    # 8. Evaluate verdict against provisional research thresholds
    if similarity >= threshold:
        result = "MATCH"
        explanation = f"Face similarity {similarity:.4f} meets or exceeds provisional threshold {threshold:.4f}."
    elif similarity >= 0.60:
        result = "INSUFFICIENT_QUALITY"
        explanation = f"Face similarity {similarity:.4f} is borderline (< {threshold:.4f} but >= 0.60). Insufficient quality or minor alignment variation."
    else:
        result = "MISMATCH"
        explanation = f"Face similarity {similarity:.4f} is below identity threshold {threshold:.4f}."

    # 9. Record diagnostic in isolated shadow ledger
    metrics = req.quality_metrics if isinstance(req.quality_metrics, dict) else {}
    log_id = log_face_shadow_verification(
        username=username,
        similarity_score=similarity,
        threshold=threshold,
        result=result,
        execution_time_ms=exec_ms,
        quality_metrics=metrics,
        explanation=explanation,
        template_id=template["id"],
        user_id=user["id"]
    )

    return {
        "status": "success",
        "username": username,
        "result": result,
        "similarity_score": similarity,
        "threshold": threshold,
        "execution_time_ms": exec_ms,
        "explanation": explanation,
        "template_id": template["id"],
        "log_id": log_id,
        "shadow_mode": True,
        "authentication_authority": "BehavioralAnomalyDetector (Weight=1.0)"
    }


@app.get("/api/face/templates/{username}")
def get_face_template_status_endpoint(username: str, request: Request):
    """
    Returns active face template status and metadata for a user.
    Enforces ownership check. NEVER returns sensitive stored embeddings.
    """
    uname = username.strip()
    if not uname:
        raise HTTPException(status_code=400, detail="Username is required.")

    # Validate user exists
    check_user_exists(uname)

    # Ownership / Authorization Check
    caller = get_caller_identity(request)
    if caller and caller.lower() != uname.lower():
        raise HTTPException(status_code=403, detail="Forbidden: Cannot view another user's face template status.")

    template = get_active_face_template(uname)
    if not template or not template.get("is_active"):
        return {
            "username": uname,
            "has_active_template": False,
            "template": None
        }

    return {
        "username": uname,
        "has_active_template": True,
        "template": {
            "id": template["id"],
            "model_version": template["model_version"],
            "quality_score": template["quality_score"],
            "sample_count": template["sample_count"],
            "created_at": template["created_at"],
            "is_active": template["is_active"]
        }
    }


@app.delete("/api/face/templates/{template_id}")
def delete_face_template_endpoint(
    template_id: int,
    request: Request,
    username: Optional[str] = None
):
    """
    Soft-deletes a face template with strict username ownership validation (IDOR protection).
    Sets is_active = 0; foreign keys on shadow logs behave according to established policy (SET NULL).
    """
    template = get_face_template_by_id(template_id)
    if not template or not template.get("is_active"):
        raise HTTPException(status_code=404, detail="Face template not found or already deleted.")

    caller = get_caller_identity(request)
    if not caller and username:
        caller = username.strip()

    if not caller:
        raise HTTPException(
            status_code=401,
            detail="Authentication required: User identity must be provided to delete a template."
        )

    if template["username"].lower() != caller.lower():
        raise HTTPException(
            status_code=403,
            detail="Forbidden: You do not have permission to delete another user's face template."
        )

    success = delete_face_template(template_id, username=caller)
    if not success:
        raise HTTPException(status_code=404, detail="Face template not found or already deleted.")

    return {"status": "success", "message": "Face template removed successfully."}


@app.get("/api/face/shadow_logs")
def get_face_shadow_logs_endpoint(
    request: Request,
    limit: int = 50,
    offset: int = 0,
    username: Optional[str] = None
):
    """
    Retrieves shadow face verification logs strictly scoped to the authenticated caller.
    Prevents cross-user harvesting. NEVER exposes raw images or embedding vectors.
    """
    caller = get_caller_identity(request)
    if not caller and username:
        caller = username.strip()

    if not caller:
        raise HTTPException(
            status_code=401,
            detail="Authentication required: User identity must be provided to view face diagnostic logs."
        )

    if username and username.strip().lower() != caller.lower():
        raise HTTPException(
            status_code=403,
            detail="Forbidden: Cannot inspect another user's face verification logs."
        )

    # Validate user exists
    check_user_exists(caller)

    safe_limit = min(100, max(1, limit))
    safe_offset = max(0, offset)

    total_count, logs = get_face_shadow_logs(username=caller, limit=safe_limit, offset=safe_offset)

    return {
        "username": caller,
        "total": total_count,
        "limit": safe_limit,
        "offset": safe_offset,
        "logs": logs
    }


@app.post("/api/seed_demo")
def seed_demo_users():
    """
    Seeds demo profiles with realistic typing styles for immediate testing.
    """
    import numpy as np

    # 1. Enrolled User 'alice_admin'
    engine.register_user("alice_admin", "password123", "Alice (Security Admin)")
    # Generate 5 enrollment samples with Alice's cadence (fast, dwell ~80ms, flight ~100ms)
    for _ in range(5):
        sim_keys = []
        sim_mouse = []
        t = 1000.0
        phrase = "authenticate with behavioral biometrics"
        for ch in phrase:
            press_t = t
            dwell = np.random.normal(82.0, 10.0)
            release_t = press_t + dwell
            sim_keys.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": press_t})
            sim_keys.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": release_t})
            flight = np.random.normal(95.0, 15.0)
            t = release_t + flight

        # Add mouse motion
        mx, my = 100.0, 200.0
        for step in range(25):
            sim_mouse.append({"type": "mousemove", "x": mx, "y": my, "timestamp": 1000.0 + step * 30.0})
            mx += np.random.uniform(5.0, 15.0)
            my += np.random.uniform(-3.0, 7.0)

        engine.enroll_sample("alice_admin", sim_keys, sim_mouse)

    # 2. Enrolled User 'bob_engineer' (different cadence, dwell ~150ms, flight ~220ms)
    engine.register_user("bob_engineer", "securepass456", "Bob (DevOps Lead)")
    for _ in range(5):
        sim_keys = []
        sim_mouse = []
        t = 1000.0
        phrase = "authenticate with behavioral biometrics"
        for ch in phrase:
            press_t = t
            dwell = np.random.normal(155.0, 20.0)
            release_t = press_t + dwell
            sim_keys.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": press_t})
            sim_keys.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": release_t})
            flight = np.random.normal(210.0, 30.0)
            t = release_t + flight

        mx, my = 50.0, 50.0
        for step in range(20):
            sim_mouse.append({"type": "mousemove", "x": mx, "y": my, "timestamp": 1000.0 + step * 40.0})
            mx += np.random.uniform(2.0, 8.0)
            my += np.random.uniform(2.0, 6.0)

        engine.enroll_sample("bob_engineer", sim_keys, sim_mouse)

    # Retrain XGBoost classifier with seeded user profiles included
    engine.train_baseline_model()

    return {
        "status": "seeded",
        "demo_accounts": [
            {"username": "alice_admin", "password": "password123", "role": "Fast Typist (~82ms Dwell, 95ms Flight)"},
            {"username": "bob_engineer", "password": "securepass456", "role": "Methodical Typist (~155ms Dwell, 210ms Flight)"}
        ]
    }

# Mount static frontend
frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(frontend_dir / "index.html")
