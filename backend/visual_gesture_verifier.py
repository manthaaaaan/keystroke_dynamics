import json
import math
import secrets
import sqlite3
import time
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from backend.database import get_connection

SUPPORTED_GESTURES = {
    "DOUBLE_BLINK",
    "TRIPLE_BLINK",
    "INDEX_FINGER_RAISED",
    "OPEN_PALM"
}

PRESET_SIGNATURES = [
    {
        "id": "preset_double_blink",
        "name": "Double Blink",
        "gesture": "DOUBLE_BLINK",
        "sequence": ["DOUBLE_BLINK"],
        "description": "Blink twice.",
        "icon": "👀"
    },
    {
        "id": "preset_triple_blink",
        "name": "Triple Blink",
        "gesture": "TRIPLE_BLINK",
        "sequence": ["TRIPLE_BLINK"],
        "description": "Blink three times.",
        "icon": "⚡"
    },
    {
        "id": "preset_open_palm",
        "name": "Open Palm",
        "gesture": "OPEN_PALM",
        "sequence": ["OPEN_PALM"],
        "description": "Show an open palm.",
        "icon": "🖐️"
    },
    {
        "id": "preset_index_finger_raised",
        "name": "Index Finger Raised",
        "gesture": "INDEX_FINGER_RAISED",
        "sequence": ["INDEX_FINGER_RAISED"],
        "description": "Raise the index finger.",
        "icon": "☝️"
    }
]

def validate_sequence(sequence: List[str], mode: Optional[str] = None) -> Tuple[bool, str]:
    """
    Validates that a gesture sequence contains recognized gesture tokens:
      - Preset signatures must contain exactly 1 recognized gesture token.
      - Custom signatures must contain 2 to 5 recognized gesture tokens.
      - If mode is not specified: accepts 1 token (for preset) or 2 to 5 tokens (for custom).
    """
    if not isinstance(sequence, list):
        return False, "Sequence must be a list of gesture tokens."

    if mode == "preset":
        if len(sequence) != 1:
            return False, "Preset signatures must contain exactly one gesture."
    elif mode == "custom":
        if len(sequence) < 2:
            return False, "Custom gesture sequence must contain at least 2 gestures."
        if len(sequence) > 5:
            return False, "Custom gesture sequence cannot exceed 5 gestures."
    else:
        if len(sequence) < 1:
            return False, "Gesture sequence must contain at least 1 gesture."
        if len(sequence) > 5:
            return False, "Gesture sequence cannot exceed 5 gestures."

    for idx, token in enumerate(sequence):
        if not isinstance(token, str) or token not in SUPPORTED_GESTURES:
            return False, f"Unsupported gesture token '{token}' at position {idx + 1}."

    return True, "Valid sequence."


def compute_timing_profile(arg1: Any, arg2: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Computes baseline mean and variance metrics for inter-gesture transition intervals
    and hold durations across successful enrollment attempts (minimum 3 attempts).
    
    Accepts either:
      compute_timing_profile(expected_sequence, attempts)
    or backward-compatible:
      compute_timing_profile(attempts)
    
    Enforces strict validation:
      - At least 3 attempts
      - Attempt tokens must match target sequence
      - Monotonic, positive, finite timestamps
      - Physiologically plausible transition bounds (80ms <= Δt <= 15000ms)
    """
    if arg2 is None:
        attempts = arg1
        if not attempts or not isinstance(attempts, list) or len(attempts) == 0:
            raise ValueError("At least 3 successful enrollment attempts are required.")
        expected_sequence = attempts[0].get("tokens", [])
    else:
        expected_sequence = arg1
        attempts = arg2

    if not isinstance(attempts, list) or len(attempts) < 3:
        raise ValueError(f"At least 3 successful enrollment attempts are required (received {len(attempts) if isinstance(attempts, list) else 0}).")

    is_valid, msg = validate_sequence(expected_sequence, mode="preset" if len(expected_sequence) == 1 else None)
    if not is_valid:
        raise ValueError(f"Invalid target sequence for enrollment: {msg}")

    seq_len = len(expected_sequence)
    num_intervals = seq_len - 1
    intervals_matrix = []
    total_durations = []
    hold_durations_matrix = []

    for i, att in enumerate(attempts):
        if not isinstance(att, dict):
            raise ValueError(f"Attempt {i+1} must be an object with 'tokens' and 'timestamps'.")

        toks = att.get("tokens")
        if not isinstance(toks, list) or toks != expected_sequence:
            raise ValueError(f"Attempt {i+1} tokens {toks} do not match the expected sequence {expected_sequence}.")

        ts = att.get("timestamps")
        if not isinstance(ts, list) or len(ts) != seq_len:
            raise ValueError(f"Attempt {i+1} must provide exactly {seq_len} timestamps (received {len(ts) if isinstance(ts, list) else 0}).")

        # Validate each timestamp
        parsed_ts = []
        for j, t in enumerate(ts):
            if not isinstance(t, (int, float)) or not math.isfinite(t):
                raise ValueError(f"Attempt {i+1} contains non-numeric, NaN, or infinite timestamp at step {j+1}: {t}")
            if t <= 0:
                raise ValueError(f"Attempt {i+1} contains non-positive timestamp at step {j+1}: {t}")
            parsed_ts.append(float(t))

        # Validate monotonic ordering and plausible interval bounds
        att_intervals = []
        for j in range(num_intervals):
            dt = parsed_ts[j+1] - parsed_ts[j]
            if dt <= 0:
                raise ValueError(f"Attempt {i+1} has non-monotonic or zero interval at transition {j+1}->{j+2} (Δt={dt:.1f}ms). Timestamps must strictly increase.")
            if dt < 80.0 or dt > 15000.0:
                raise ValueError(f"Attempt {i+1} interval Δt={dt:.1f}ms at transition {j+1}->{j+2} is outside plausible bounds (80ms - 15000ms).")
            att_intervals.append(dt)

        intervals_matrix.append(att_intervals)
        total_durations.append(parsed_ts[-1] - parsed_ts[0])

        holds = att.get("hold_durations")
        if holds and isinstance(holds, list) and len(holds) == seq_len:
            parsed_holds = []
            for h in holds:
                if not isinstance(h, (int, float)) or not math.isfinite(h) or h <= 0:
                    parsed_holds = None
                    break
                parsed_holds.append(float(h))
            if parsed_holds:
                hold_durations_matrix.append(parsed_holds)

    intervals_arr = np.array(intervals_matrix, dtype=float)
    if num_intervals > 0:
        intervals_mean = np.mean(intervals_arr, axis=0).tolist()
        # Safe standard deviation floor (150ms) prevents zero-variance overfitting
        intervals_std = np.maximum(np.std(intervals_arr, axis=0), 150.0).tolist()
    else:
        intervals_mean = []
        intervals_std = []

    total_mean = float(np.mean(total_durations))
    total_std = float(max(float(np.std(total_durations)), 250.0))

    if len(hold_durations_matrix) == len(attempts):
        holds_arr = np.array(hold_durations_matrix, dtype=float)
        holds_mean = np.mean(holds_arr, axis=0).tolist()
        holds_std = np.maximum(np.std(holds_arr, axis=0), 80.0).tolist()
    else:
        holds_mean = [320.0] * seq_len
        holds_std = [100.0] * seq_len

    return {
        "sequence_length": seq_len,
        "intervals_mean": intervals_mean,
        "intervals_std": intervals_std,
        "total_duration_mean": total_mean,
        "total_duration_std": total_std,
        "holds_mean": holds_mean,
        "holds_std": holds_std,
        "num_attempts": len(attempts)
    }


def verify_gesture_sequence(template: Dict[str, Any], attempt: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compares an attempted gesture execution against an enrolled template.
    Evaluates:
      1. Sequence length completeness (identifies missing or additional gestures)
      2. Timestamp sanity (positive, finite, strictly monotonic, within timeout limits)
      3. Strict sequential gesture token matching
      4. Independent behavioral timing gate:
         - Timing score must be >= 0.30 (score of 0.0 NEVER qualifies as a MATCH)
         - Mean absolute interval delta must be <= 1200ms

    Returns result: 'MATCH', 'MISMATCH', or 'INSUFFICIENT_DATA' with human-readable explanation.
    DISCLAIMER: Treated as an experimental behavioral signature, not absolute identity proof.
    """
    expected_sequence = template.get("sequence", [])
    timing_profile = template.get("timing_profile", {})

    attempt_tokens = attempt.get("tokens", [])
    attempt_timestamps = attempt.get("timestamps", [])

    # 1. Check for empty or missing data
    if not attempt_tokens or not attempt_timestamps:
        return {
            "result": "INSUFFICIENT_DATA",
            "match_score": 0.0,
            "timing_score": 0.0,
            "token_match": False,
            "timing_match": False,
            "explanation": "No gesture events or timestamps were detected in this verification attempt.",
            "details": {"expected_length": len(expected_sequence), "attempted_length": 0}
        }

    # 2. Check completeness (missing or extra gestures)
    if len(attempt_tokens) < len(expected_sequence):
        return {
            "result": "INSUFFICIENT_DATA",
            "match_score": float(len(attempt_tokens) / max(1, len(expected_sequence)) * 0.4),
            "timing_score": 0.0,
            "token_match": False,
            "timing_match": False,
            "explanation": f"Incomplete sequence: detected {len(attempt_tokens)} of {len(expected_sequence)} required gestures. Missing remaining steps.",
            "details": {
                "expected": expected_sequence,
                "detected": attempt_tokens,
                "missing_count": len(expected_sequence) - len(attempt_tokens)
            }
        }

    if len(attempt_tokens) > len(expected_sequence):
        return {
            "result": "MISMATCH",
            "match_score": 0.20,
            "timing_score": 0.0,
            "token_match": False,
            "timing_match": False,
            "explanation": f"Additional spurious gestures detected: expected {len(expected_sequence)} gestures, but received {len(attempt_tokens)}. Strict sequence alignment failed.",
            "details": {
                "expected": expected_sequence,
                "detected": attempt_tokens,
                "extra_count": len(attempt_tokens) - len(expected_sequence)
            }
        }

    # 3. Validate timestamps (finite, positive, strictly monotonic)
    if len(attempt_timestamps) != len(expected_sequence):
        return {
            "result": "MISMATCH",
            "match_score": 0.0,
            "timing_score": 0.0,
            "token_match": False,
            "timing_match": False,
            "explanation": f"Timestamp count ({len(attempt_timestamps)}) does not match expected gesture sequence count ({len(expected_sequence)}).",
            "details": {"expected_timestamps": len(expected_sequence), "received_timestamps": len(attempt_timestamps)}
        }

    parsed_ts = []
    for idx, t in enumerate(attempt_timestamps):
        if not isinstance(t, (int, float)) or not math.isfinite(t):
            return {
                "result": "MISMATCH",
                "match_score": 0.0,
                "timing_score": 0.0,
                "token_match": False,
                "timing_match": False,
                "explanation": f"Invalid non-finite or non-numeric timestamp detected at step {idx + 1}.",
                "details": {"invalid_timestamp": str(t), "step": idx + 1}
            }
        if t <= 0:
            return {
                "result": "MISMATCH",
                "match_score": 0.0,
                "timing_score": 0.0,
                "token_match": False,
                "timing_match": False,
                "explanation": f"Invalid negative or zero timestamp ({t}) detected at step {idx + 1}.",
                "details": {"invalid_timestamp": t, "step": idx + 1}
            }
        parsed_ts.append(float(t))

    # Check strictly monotonic ordering
    for idx in range(len(parsed_ts) - 1):
        dt = parsed_ts[idx + 1] - parsed_ts[idx]
        if dt == 0:
            return {
                "result": "MISMATCH",
                "match_score": 0.0,
                "timing_score": 0.0,
                "token_match": False,
                "timing_match": False,
                "explanation": f"Zero interval detected between step {idx + 1} and step {idx + 2} (physically impossible simultaneous gestures).",
                "details": {"step": idx + 1, "delta_ms": 0.0}
            }
        if dt < 0:
            return {
                "result": "MISMATCH",
                "match_score": 0.0,
                "timing_score": 0.0,
                "token_match": False,
                "timing_match": False,
                "explanation": f"Non-monotonic timestamps detected (chronological reversal) between step {idx + 1} and step {idx + 2} (Δt={dt:.1f}ms).",
                "details": {"step": idx + 1, "delta_ms": dt}
            }
        if dt > 30000.0:
            return {
                "result": "MISMATCH",
                "match_score": 0.10,
                "timing_score": 0.0,
                "token_match": False,
                "timing_match": False,
                "explanation": f"Extreme gesture transition timeout (>30 seconds) between step {idx + 1} and step {idx + 2}.",
                "details": {"step": idx + 1, "delta_ms": dt}
            }

    # 4. Check exact ordered token alignment
    for idx, (exp_token, det_token) in enumerate(zip(expected_sequence, attempt_tokens)):
        if exp_token != det_token:
            return {
                "result": "MISMATCH",
                "match_score": float(idx / len(expected_sequence) * 0.4),
                "timing_score": 0.0,
                "token_match": False,
                "timing_match": False,
                "explanation": f"Gesture mismatch at step {idx + 1}: expected '{exp_token}', but detected '{det_token}'. Sequence order was violated.",
                "details": {
                    "failed_step": idx + 1,
                    "expected_token": exp_token,
                    "detected_token": det_token
                }
            }

    # 5. Timing Evaluation (Order is verified 100% correct)
    num_intervals = len(expected_sequence) - 1
    timing_score = 1.0
    mean_abs_delta = 0.0
    z_scores = []

    if num_intervals > 0:
        attempt_intervals = [parsed_ts[j+1] - parsed_ts[j] for j in range(num_intervals)]

        exp_means = timing_profile.get("intervals_mean", [])
        exp_stds = timing_profile.get("intervals_std", [])

        if len(exp_means) == num_intervals and len(exp_stds) == num_intervals:
            deltas = []
            for j in range(num_intervals):
                diff = abs(attempt_intervals[j] - exp_means[j])
                deltas.append(diff)
                safe_std = max(float(exp_stds[j]), 150.0)
                z = diff / safe_std
                z_scores.append(z)

            mean_abs_delta = float(np.mean(deltas))
            mean_z = float(np.mean(z_scores))
            # Smooth timing score: 1.0 at z=0, down to 0.0 at z>=3.0
            timing_score = float(max(0.0, min(1.0, 1.0 - (mean_z / 3.0))))
        else:
            # Fallback if profile intervals not calibrated
            timing_score = 0.50
            mean_abs_delta = 200.0
    else:
        # Single-gesture sequence: no inter-gesture intervals exist.
        # Evaluate hold duration if present in both attempt and timing profile
        attempt_holds = attempt.get("hold_durations", [])
        exp_holds_mean = timing_profile.get("holds_mean", [])
        exp_holds_std = timing_profile.get("holds_std", [])
        if (attempt_holds and isinstance(attempt_holds, list) and len(attempt_holds) == 1
                and exp_holds_mean and exp_holds_std):
            try:
                h_val = float(attempt_holds[0])
                exp_h = float(exp_holds_mean[0])
                std_h = max(float(exp_holds_std[0]), 80.0)
                diff = abs(h_val - exp_h)
                mean_abs_delta = diff
                z = diff / std_h
                z_scores.append(z)
                timing_score = float(max(0.0, min(1.0, 1.0 - (z / 3.0))))
            except (ValueError, TypeError, IndexError):
                timing_score = 1.0
                mean_abs_delta = 0.0
        else:
            timing_score = 1.0
            mean_abs_delta = 0.0

    # Composite behavioral score
    match_score = float(0.50 + 0.50 * timing_score)

    # 6. Independent Timing Acceptance Gate
    # A timing score of 0.0 (or below 0.30) or an excessive mean interval delta (>1200ms)
    # MUST ALWAYS reject the verification as a MISMATCH.
    if timing_score < 0.30 or mean_abs_delta > 1200.0:
        return {
            "result": "MISMATCH",
            "match_score": round(match_score, 4),
            "timing_score": round(timing_score, 4),
            "token_match": True,
            "timing_match": False,
            "explanation": f"Gesture tokens matched in order, but timing anomaly detected: failed behavioral timing verification (timing score: {timing_score*100:.1f}%, mean delta: {mean_abs_delta:.0f}ms; required score >= 30.0% and delta <= 1200ms).",
            "details": {
                "mean_interval_delta_ms": round(mean_abs_delta, 1),
                "timing_score": round(timing_score, 4),
                "z_scores": [round(z, 2) for z in z_scores]
            }
        }

    return {
        "result": "MATCH",
        "match_score": round(match_score, 4),
        "timing_score": round(timing_score, 4),
        "token_match": True,
        "timing_match": True,
        "explanation": f"Gesture sequence verified successfully with consistent behavioral cadence (timing score: {timing_score*100:.1f}%, mean interval delta: {mean_abs_delta:.0f}ms). Note: Experimental behavioral signature; does not guarantee identity proof.",
        "details": {
            "mean_interval_delta_ms": round(mean_abs_delta, 1),
            "timing_score": round(timing_score, 4),
            "z_scores": [round(z, 2) for z in z_scores]
        }
    }


# ============================================================================
# Database Persistence Services
# ============================================================================

def save_visual_gesture_template(
    username: str,
    signature_name: str,
    sequence: List[str],
    timing_profile: Dict[str, Any],
    attempts_count: int = 3,
    mode: Optional[str] = None
) -> Dict[str, Any]:
    """
    Saves an enrolled visual gesture template into SQLite.
    Resolves user_id via username. Parameterized queries only.
    """
    is_valid, msg = validate_sequence(sequence, mode=mode)
    if not is_valid:
        raise ValueError(msg)

    conn = get_connection()
    cursor = conn.cursor()

    # Find user_id
    cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise ValueError(f"User '{username}' not found.")
    user_id = row["id"]

    now_iso = datetime.now().isoformat()
    seq_json = json.dumps(sequence)
    timing_json = json.dumps(timing_profile)

    cursor.execute("""
        INSERT INTO visual_gesture_templates (
            user_id, username, signature_name, sequence_json, timing_profile_json,
            enrollment_attempts_count, created_at, is_active
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
    """, (user_id, username, signature_name, seq_json, timing_json, attempts_count, now_iso))

    template_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return {
        "id": template_id,
        "user_id": user_id,
        "username": username,
        "signature_name": signature_name,
        "sequence": sequence,
        "timing_profile": timing_profile,
        "created_at": now_iso
    }


def get_user_visual_gesture_templates(username: str) -> List[Dict[str, Any]]:
    """
    Retrieves all active gesture templates for a given user.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, user_id, username, signature_name, sequence_json,
               timing_profile_json, enrollment_attempts_count, created_at, is_active
        FROM visual_gesture_templates
        WHERE username = ? AND is_active = 1
        ORDER BY id DESC
    """, (username,))
    rows = cursor.fetchall()
    conn.close()

    templates = []
    for r in rows:
        templates.append({
            "id": r["id"],
            "user_id": r["user_id"],
            "username": r["username"],
            "signature_name": r["signature_name"],
            "sequence": json.loads(r["sequence_json"]),
            "timing_profile": json.loads(r["timing_profile_json"]),
            "enrollment_attempts_count": r["enrollment_attempts_count"],
            "created_at": r["created_at"],
            "is_active": bool(r["is_active"])
        })
    return templates


def get_visual_gesture_template_by_id(template_id: int) -> Optional[Dict[str, Any]]:
    """
    Fetches a specific template by its primary key ID.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, user_id, username, signature_name, sequence_json,
               timing_profile_json, enrollment_attempts_count, created_at, is_active
        FROM visual_gesture_templates
        WHERE id = ? AND is_active = 1
    """, (template_id,))
    r = cursor.fetchone()
    conn.close()

    if not r:
        return None
    return {
        "id": r["id"],
        "user_id": r["user_id"],
        "username": r["username"],
        "signature_name": r["signature_name"],
        "sequence": json.loads(r["sequence_json"]),
        "timing_profile": json.loads(r["timing_profile_json"]),
        "enrollment_attempts_count": r["enrollment_attempts_count"],
        "created_at": r["created_at"],
        "is_active": bool(r["is_active"])
    }


def delete_visual_gesture_template(template_id: int, username: Optional[str] = None) -> bool:
    """
    Soft-deletes an enrolled template, enforcing user ownership if username is provided.
    """
    conn = get_connection()
    cursor = conn.cursor()
    if username:
        cursor.execute(
            "UPDATE visual_gesture_templates SET is_active = 0 WHERE id = ? AND username = ? AND is_active = 1",
            (template_id, username.strip())
        )
    else:
        cursor.execute(
            "UPDATE visual_gesture_templates SET is_active = 0 WHERE id = ? AND is_active = 1",
            (template_id,)
        )
    affected = cursor.rowcount
    conn.commit()
    conn.close()
    return affected > 0


def create_update_authorization(username: str, template_id: int, ttl_seconds: int = 600) -> str:
    """
    Issues a cryptographically secure, single-use, short-lived update authorization token
    after successful visual gesture signature verification (MATCH).
    Strictly bound to the specific user and template.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, user_id, username FROM visual_gesture_templates WHERE id = ? AND username = ? AND is_active = 1",
        (template_id, username.strip())
    )
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise ValueError(f"Active template ID {template_id} for user '{username}' not found.")

    token = secrets.token_urlsafe(32)
    now_ts = time.time()
    expires_at = now_ts + ttl_seconds
    now_iso = datetime.now().isoformat()

    cursor.execute("""
        INSERT INTO visual_gesture_update_tokens (
            token, user_id, username, template_id, expires_at, is_consumed, created_at
        ) VALUES (?, ?, ?, ?, ?, 0, ?)
    """, (token, row["user_id"], username.strip(), template_id, expires_at, now_iso))

    conn.commit()
    conn.close()
    return token


def validate_and_consume_update_authorization(username: str, template_id: int, token: str) -> bool:
    """
    Validates that the provided update token is valid, active, matches the user and template,
    has not expired, and has not been previously consumed.
    If valid, atomically marks the token consumed (is_consumed = 1) and returns True.
    Otherwise returns False.
    """
    if not token or not isinstance(token, str):
        return False

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, username, template_id, expires_at, is_consumed
        FROM visual_gesture_update_tokens
        WHERE token = ?
    """, (token.strip(),))
    row = cursor.fetchone()

    if not row:
        conn.close()
        return False

    now_ts = time.time()
    if row["is_consumed"] != 0:
        conn.close()
        return False

    if row["expires_at"] < now_ts:
        conn.close()
        return False

    if row["template_id"] != template_id:
        conn.close()
        return False

    if row["username"].lower() != username.strip().lower():
        conn.close()
        return False

    # Atomically consume the token
    cursor.execute(
        "UPDATE visual_gesture_update_tokens SET is_consumed = 1 WHERE id = ?",
        (row["id"],)
    )
    conn.commit()
    conn.close()
    return True


def update_visual_gesture_template(
    template_id: int,
    username: str,
    signature_name: str,
    sequence: List[str],
    timing_profile: Dict[str, Any],
    attempts_count: int,
    update_auth_token: str,
    mode: Optional[str] = None
) -> Dict[str, Any]:
    """
    Securely updates an existing template with a new signature name, sequence, and calibrated timing profile.
    MANDATORY PRE-AUTHENTICATION ENFORCEMENT:
    Requires a valid, unconsumed update authorization token bound to this template and user.
    Raises PermissionError if the token is invalid, expired, or already consumed.
    """
    is_authorized = validate_and_consume_update_authorization(username, template_id, update_auth_token)
    if not is_authorized:
        raise PermissionError("Forbidden: Invalid, expired, or previously consumed update authorization token. Prior verification required.")

    is_valid, msg = validate_sequence(sequence, mode=mode)
    if not is_valid:
        raise ValueError(msg)

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, user_id FROM visual_gesture_templates WHERE id = ? AND username = ? AND is_active = 1",
        (template_id, username.strip())
    )
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise ValueError(f"Active template ID {template_id} for user '{username}' not found.")

    now_iso = datetime.now().isoformat()
    seq_json = json.dumps(sequence)
    timing_json = json.dumps(timing_profile)

    cursor.execute("""
        UPDATE visual_gesture_templates
        SET signature_name = ?, sequence_json = ?, timing_profile_json = ?,
            enrollment_attempts_count = ?, created_at = ?
        WHERE id = ? AND username = ? AND is_active = 1
    """, (signature_name.strip(), seq_json, timing_json, attempts_count, now_iso, template_id, username.strip()))

    conn.commit()
    conn.close()

    return {
        "id": template_id,
        "user_id": row["user_id"],
        "username": username.strip(),
        "signature_name": signature_name.strip(),
        "sequence": sequence,
        "timing_profile": timing_profile,
        "created_at": now_iso,
        "is_active": True
    }


def log_visual_gesture_shadow_verification(
    username: str,
    signature_name: str,
    attempted_sequence: List[str],
    expected_sequence: List[str],
    result: str,
    match_score: float,
    timing_score: float,
    explanation: str,
    template_id: Optional[int] = None
) -> int:
    """
    Records an experimental shadow verification check in visual_gesture_shadow_logs.
    Never grants or denies authentication. Strictly diagnostic.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    user_id = row["id"] if row else None

    now_iso = datetime.now().isoformat()
    cursor.execute("""
        INSERT INTO visual_gesture_shadow_logs (
            timestamp, user_id, username, template_id, signature_name,
            attempted_sequence_json, expected_sequence_json, result,
            match_score, timing_score, explanation
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        now_iso, user_id, username, template_id, signature_name,
        json.dumps(attempted_sequence), json.dumps(expected_sequence),
        result, float(match_score), float(timing_score), explanation
    ))

    log_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return log_id


def get_visual_gesture_shadow_logs(limit: int = 50, username: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Fetches the recent shadow verification logs, optionally scoped to a specific user.
    """
    conn = get_connection()
    cursor = conn.cursor()
    if username:
        cursor.execute("""
            SELECT id, timestamp, user_id, username, template_id, signature_name,
                   attempted_sequence_json, expected_sequence_json, result,
                   match_score, timing_score, explanation
            FROM visual_gesture_shadow_logs
            WHERE username = ?
            ORDER BY id DESC
            LIMIT ?
        """, (username.strip(), min(200, max(1, limit))))
    else:
        cursor.execute("""
            SELECT id, timestamp, user_id, username, template_id, signature_name,
                   attempted_sequence_json, expected_sequence_json, result,
                   match_score, timing_score, explanation
            FROM visual_gesture_shadow_logs
            ORDER BY id DESC
            LIMIT ?
        """, (min(200, max(1, limit)),))
    rows = cursor.fetchall()
    conn.close()

    logs = []
    for r in rows:
        logs.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "user_id": r["user_id"],
            "username": r["username"],
            "template_id": r["template_id"],
            "signature_name": r["signature_name"],
            "attempted_sequence": json.loads(r["attempted_sequence_json"]),
            "expected_sequence": json.loads(r["expected_sequence_json"]),
            "result": r["result"],
            "match_score": r["match_score"],
            "timing_score": r["timing_score"],
            "explanation": r["explanation"]
        })
    return logs
