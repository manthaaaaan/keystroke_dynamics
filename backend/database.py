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

    conn.commit()
    conn.close()

# Initialize DB on module import
init_db()
