import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import BASE_DIR
from backend.authentication_engine import AuthenticationEngine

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

@app.get("/api/status")
def get_system_status():
    users = engine.get_registered_users()
    metrics = engine.xgb_authenticator.metrics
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
        },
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
