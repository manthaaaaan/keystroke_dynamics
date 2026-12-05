import sqlite3
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from backend.config import DB_PATH

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    # Users table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        full_name TEXT,
        created_at TEXT NOT NULL,
        is_enrolled INTEGER DEFAULT 0,
        enrollment_count INTEGER DEFAULT 0,
        baseline_profile TEXT
    )
    """)

    # Raw behavioral sessions for training / retraining
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS behavioral_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        sample_type TEXT NOT NULL, -- 'enrollment' or 'auth'
        keystroke_data TEXT NOT NULL,
        mouse_data TEXT NOT NULL,
        features_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )
    """)

    # Authentication audit logs
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS auth_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        username TEXT NOT NULL,
        event_type TEXT NOT NULL, -- 'login' or 'continuous_monitor'
        decision TEXT NOT NULL, -- 'GRANTED', 'STEP_UP_2FA', 'DENIED'
        confidence_score REAL,
        anomaly_score REAL,
        risk_level TEXT,
        details_json TEXT,
        timestamp TEXT NOT NULL
    )
    """)

    # Phase 2: Siamese MLP Controlled Shadow Validation Logs
    # Strictly diagnostic: Contains NO passwords, NO raw keystrokes, and NO sensitive timing arrays.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS siamese_shadow_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        claimed_user TEXT NOT NULL,
        similarity_score REAL,
        gallery_size INTEGER,
        aggregation_method TEXT NOT NULL,
        predicted_match INTEGER NOT NULL, -- 1 for True, 0 for False
        decision_threshold REAL NOT NULL,
        existing_anomaly_score REAL NOT NULL,
        existing_decision TEXT NOT NULL, -- 'GRANTED', 'STEP_UP_2FA', 'DENIED'
        event_type TEXT DEFAULT 'login', -- 'login' or 'continuous_monitor'
        ground_truth_label TEXT DEFAULT 'unlabelled' -- 'unlabelled', 'genuine', 'impostor'
    )
    """)

    # Phase 2.2: Visual Gesture Behavioral Signature Templates
    # Stores discrete gesture tokens and timing profiles only. NEVER stores video or images.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS visual_gesture_templates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        username TEXT NOT NULL,
        signature_name TEXT NOT NULL,
        sequence_json TEXT NOT NULL, -- JSON array of gesture tokens, e.g. ["DOUBLE_BLINK", "OPEN_PALM"]
        timing_profile_json TEXT NOT NULL, -- JSON object of intervals_mean, intervals_std, hold_mean, total_duration
        enrollment_attempts_count INTEGER DEFAULT 3,
        created_at TEXT NOT NULL,
        is_active INTEGER DEFAULT 1,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """)

    # Phase 2.2: Visual Gesture Controlled Shadow Verification Logs
    # Experimental diagnostics ledger: records verification attempts against enrolled templates.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS visual_gesture_shadow_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        user_id INTEGER,
        username TEXT NOT NULL,
        template_id INTEGER,
        signature_name TEXT NOT NULL,
        attempted_sequence_json TEXT NOT NULL,
        expected_sequence_json TEXT NOT NULL,
        result TEXT NOT NULL, -- 'MATCH', 'MISMATCH', 'INSUFFICIENT_DATA'
        match_score REAL NOT NULL, -- Combined confidence / alignment score [0.0 - 1.0]
        timing_score REAL NOT NULL, -- Timing agreement score [0.0 - 1.0]
        explanation TEXT NOT NULL,
        FOREIGN KEY (template_id) REFERENCES visual_gesture_templates(id) ON DELETE SET NULL
    )
    """)

    # Visual Gesture Update Authorization Tokens
    # Single-use, short-lived tokens generated upon successful prior verification of an existing signature
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS visual_gesture_update_tokens (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        token TEXT UNIQUE NOT NULL,
        user_id INTEGER NOT NULL,
        username TEXT NOT NULL,
        template_id INTEGER NOT NULL,
        expires_at REAL NOT NULL,
        is_consumed INTEGER DEFAULT 0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        FOREIGN KEY (template_id) REFERENCES visual_gesture_templates(id) ON DELETE CASCADE
    )
    """)

    # Phase F-1: Face Recognition / Verification Enrolled Templates
    # Stores 512-dimensional L2-normalized float embedding vectors only.
    # Zero raw camera frames or facial images are ever stored.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS face_templates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        username TEXT NOT NULL,
        embedding_json TEXT NOT NULL,
        model_version TEXT NOT NULL,
        quality_score REAL NOT NULL,
        sample_count INTEGER DEFAULT 3,
        created_at TEXT NOT NULL,
        is_active INTEGER DEFAULT 1,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """)

    # Phase F-1: Face Verification Controlled Shadow Diagnostic Logs
    # Strictly experimental diagnostic records. Never influences primary authentication decisions.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS face_shadow_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        user_id INTEGER,
        username TEXT NOT NULL,
        template_id INTEGER,
        similarity_score REAL NOT NULL,
        threshold REAL NOT NULL,
        result TEXT NOT NULL,
        execution_time_ms REAL NOT NULL,
        quality_metrics_json TEXT NOT NULL,
        explanation TEXT NOT NULL,
        FOREIGN KEY (template_id) REFERENCES face_templates(id) ON DELETE SET NULL
    )
    """)

    conn.commit()
    conn.close()

# Initialize DB on module import
init_db()
