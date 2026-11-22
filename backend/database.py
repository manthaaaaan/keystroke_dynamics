import sqlite3
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from backend.config import DB_PATH

def get_connection():
    conn = sqlite3.connect(DB_PATH)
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

    conn.commit()
    conn.close()

# Initialize DB on module import
init_db()
