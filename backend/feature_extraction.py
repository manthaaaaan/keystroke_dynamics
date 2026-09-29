import numpy as np
from typing import List, Dict, Any, Tuple
from backend.preprocessing import DataPreprocessor

# Consistent feature names for ML models
FEATURE_NAMES = [
    "dwell_mean",
    "dwell_std",
    "dwell_median",
    "dwell_min",
    "dwell_max",
    "flight_ud_mean",
    "flight_ud_std",
    "flight_ud_median",
    "flight_dd_mean",
    "flight_dd_std",
    "flight_dd_median",
    "typing_speed_cps",      # Characters per second
    "pause_frequency",       # Hesitations / pauses > 400ms
    "backspace_ratio",       # Error correction tendency
    "mouse_mean_velocity",
    "mouse_max_velocity",
    "mouse_velocity_std",
    "mouse_curvature_ratio", # Trajectory efficiency (straight / total)
    "mouse_click_dwell_mean" # Click hold duration
]

class FeatureExtractor:
    """
    Phase 2: Feature Extraction
    Transforms cleaned keystrokes and mouse interaction telemetry into
    a dense biometric representation vector.
    """

    @classmethod
    def extract_features(cls, raw_keystrokes: List[Dict[str, Any]], raw_mouse: List[Dict[str, Any]]) -> Dict[str, Any]:
        keystrokes = DataPreprocessor.clean_keystrokes(raw_keystrokes)
        mouse_info = DataPreprocessor.clean_mouse_events(raw_mouse)

        # 1. Dwell Times (Hold times)
        dwell_times = [k["dwell_time"] for k in keystrokes]
        if not dwell_times:
            dwell_times = [100.0]  # Fallback default baseline

        dwell_mean = float(np.mean(dwell_times))
        dwell_std = float(np.std(dwell_times)) if len(dwell_times) > 1 else 0.0
        dwell_median = float(np.median(dwell_times))
        dwell_min = float(np.min(dwell_times))
        dwell_max = float(np.max(dwell_times))

        # 2. Flight Times (Up-to-Down and Down-to-Down)
        flight_ud_times = []
        flight_dd_times = []
        pauses = 0

        for i in range(len(keystrokes) - 1):
            k1 = keystrokes[i]
            k2 = keystrokes[i + 1]

            ud = k2["press_time"] - k1["release_time"]
            dd = k2["press_time"] - k1["press_time"]

            # Filter unrealistic idle flight times (e.g. user walked away)
            if -300 <= ud <= 3000:
                flight_ud_times.append(float(ud))
                if ud > 400:
                    pauses += 1

            if 20 <= dd <= 3500:
                flight_dd_times.append(float(dd))

        if not flight_ud_times:
            flight_ud_times = [150.0]
        if not flight_dd_times:
            flight_dd_times = [250.0]

        flight_ud_mean = float(np.mean(flight_ud_times))
        flight_ud_std = float(np.std(flight_ud_times)) if len(flight_ud_times) > 1 else 0.0
        flight_ud_median = float(np.median(flight_ud_times))

        flight_dd_mean = float(np.mean(flight_dd_times))
        flight_dd_std = float(np.std(flight_dd_times)) if len(flight_dd_times) > 1 else 0.0
        flight_dd_median = float(np.median(flight_dd_times))

        # 3. Typing Rhythm & Speed
        if len(keystrokes) >= 2:
            total_duration_sec = (keystrokes[-1]["release_time"] - keystrokes[0]["press_time"]) / 1000.0
            if total_duration_sec > 0.1:
                typing_speed_cps = float(len(keystrokes) / total_duration_sec)
            else:
                typing_speed_cps = 3.5
        else:
            typing_speed_cps = 3.5

        pause_frequency = float(pauses / max(1, len(keystrokes) - 1))

        # 4. Error Correction (Backspace / Delete)
        backspaces = sum(1 for k in keystrokes if k.get("key") in ("Backspace", "Delete"))
        backspace_ratio = float(backspaces / max(1, len(keystrokes)))

        # 5. Mouse Patterns
        mouse_mean_velocity = mouse_info.get("mean_velocity", 0.0)
        mouse_max_velocity = mouse_info.get("max_velocity", 0.0)
        mouse_velocity_std = mouse_info.get("velocity_std", 0.0)

        total_dist = mouse_info.get("total_distance", 0.0)
        straight_dist = mouse_info.get("straight_distance", 0.0)
        curvature_ratio = float(straight_dist / total_dist) if total_dist > 1.0 else 1.0

        click_durations = mouse_info.get("click_durations", [])
        click_dwell_mean = float(np.mean(click_durations)) if click_durations else 85.0

        # Construct vector
        feature_dict = {
            "dwell_mean": dwell_mean,
            "dwell_std": dwell_std,
            "dwell_median": dwell_median,
            "dwell_min": dwell_min,
            "dwell_max": dwell_max,
            "flight_ud_mean": flight_ud_mean,
            "flight_ud_std": flight_ud_std,
            "flight_ud_median": flight_ud_median,
            "flight_dd_mean": flight_dd_mean,
            "flight_dd_std": flight_dd_std,
            "flight_dd_median": flight_dd_median,
            "typing_speed_cps": typing_speed_cps,
            "pause_frequency": pause_frequency,
            "backspace_ratio": backspace_ratio,
            "mouse_mean_velocity": mouse_mean_velocity,
            "mouse_max_velocity": mouse_max_velocity,
            "mouse_velocity_std": mouse_velocity_std,
            "mouse_curvature_ratio": curvature_ratio,
            "mouse_click_dwell_mean": click_dwell_mean
        }

        feature_vector = [feature_dict[name] for name in FEATURE_NAMES]

        return {
            "feature_dict": feature_dict,
            "feature_vector": feature_vector,
            "feature_names": FEATURE_NAMES,
            "sample_counts": {
                "keystrokes": len(keystrokes),
                "mouse_points": len(mouse_info.get("trajectory", [])),
                "clicks": len(mouse_info.get("clicks", []))
            }
        }
