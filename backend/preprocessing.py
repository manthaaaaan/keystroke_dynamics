import numpy as np
from typing import List, Dict, Any, Tuple
from backend.config import MIN_DWELL_TIME_MS, MAX_DWELL_TIME_MS, MIN_FLIGHT_TIME_MS, MAX_FLIGHT_TIME_MS

class DataPreprocessor:
    """
    Phase 1: Preprocessing & Data Cleaning
    Cleans raw keystroke and mouse interaction streams.
    Removes jitter, abnormal pauses, outlier timing, and aligns sequences.
    """

    @staticmethod
    def clean_keystrokes(raw_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Sorts events by timestamp, pairs keydown and keyup events into keystrokes,
        and eliminates invalid dwell durations (e.g. accidental key repeats or stuck keys).
        """
        if not raw_events:
            return []

        # Ensure events are sorted by timestamp
        sorted_events = sorted(raw_events, key=lambda e: e.get("timestamp", 0))

        # Pair keydown with keyup
        keystrokes = []
        pending_downs: Dict[str, Dict[str, Any]] = {}

        for evt in sorted_events:
            event_type = evt.get("type")
            key = evt.get("key", "")
            ts = evt.get("timestamp", 0)

            if event_type == "keydown":
                # If key is already down (e.g. auto-repeat), retain first press or update
                if key not in pending_downs:
                    pending_downs[key] = evt
            elif event_type == "keyup":
                if key in pending_downs:
                    down_evt = pending_downs.pop(key)
                    press_time = down_evt.get("timestamp", 0)
                    release_time = ts
                    dwell_time = release_time - press_time

                    # Filter extreme outliers
                    if MIN_DWELL_TIME_MS <= dwell_time <= MAX_DWELL_TIME_MS:
                        keystrokes.append({
                            "key": key,
                            "press_time": press_time,
                            "release_time": release_time,
                            "dwell_time": float(dwell_time),
                            "code": down_evt.get("code", "")
                        })

        # Sort paired keystrokes by press_time
        keystrokes.sort(key=lambda k: k["press_time"])
        return keystrokes

    @staticmethod
    def clean_mouse_events(raw_mouse: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Processes cursor movement, click intervals, and trajectory.
        Computes velocity and trajectory curvature while filtering sensor noise.
        """
        if not raw_mouse:
            return {
                "trajectory": [],
                "clicks": [],
                "total_distance": 0.0,
                "straight_distance": 0.0,
                "mean_velocity": 0.0,
                "click_durations": []
            }

        movements = [m for m in raw_mouse if m.get("type") == "mousemove"]
        clicks = [m for m in raw_mouse if m.get("type") in ("mousedown", "mouseup", "click")]

        # Clean trajectory
        trajectory = []
        total_distance = 0.0
        velocities = []

        if len(movements) >= 2:
            prev = movements[0]
            trajectory.append((prev.get("x", 0), prev.get("y", 0), prev.get("timestamp", 0)))
            for curr in movements[1:]:
                dx = curr.get("x", 0) - prev.get("x", 0)
                dy = curr.get("y", 0) - prev.get("y", 0)
                dt = (curr.get("timestamp", 0) - prev.get("timestamp", 0)) / 1000.0  # seconds

                dist = np.sqrt(dx * dx + dy * dy)
                if dist > 0.5: # Noise threshold
                    total_distance += dist
                    trajectory.append((curr.get("x", 0), curr.get("y", 0), curr.get("timestamp", 0)))
                    if dt > 0.001:
                        velocities.append(dist / dt)
                    prev = curr

        straight_distance = 0.0
        if len(trajectory) >= 2:
            start_x, start_y = trajectory[0][0], trajectory[0][1]
            end_x, end_y = trajectory[-1][0], trajectory[-1][1]
            straight_distance = float(np.sqrt((end_x - start_x)**2 + (end_y - start_y)**2))

        # Click durations
        click_durations = []
        down_ts = None
        for c in clicks:
            if c.get("type") == "mousedown":
                down_ts = c.get("timestamp")
            elif c.get("type") == "mouseup" and down_ts is not None:
                duration = c.get("timestamp") - down_ts
                if 10.0 <= duration <= 1000.0:
                    click_durations.append(float(duration))
                down_ts = None

        return {
            "trajectory": trajectory,
            "clicks": clicks,
            "total_distance": float(total_distance),
            "straight_distance": float(straight_distance),
            "mean_velocity": float(np.mean(velocities)) if velocities else 0.0,
            "max_velocity": float(np.max(velocities)) if velocities else 0.0,
            "velocity_std": float(np.std(velocities)) if velocities else 0.0,
            "click_durations": click_durations
        }
