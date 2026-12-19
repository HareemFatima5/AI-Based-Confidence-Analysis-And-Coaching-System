"""Quality-aware descriptive features; independent of confidence model scores."""
from math import isfinite
from statistics import median

VERSION = "behavior-v1"
# Values and units are kept consistent across session and baseline.
SPECS = {
    "audio": {
        "speech_rate_wpm": ("audio_feature_speech_rate_wpm", "Speaking pace", "WPM"),
        "fillers_per_min": ("audio_feature_fillers_per_min", "Detected filler rate", "/min"),
        "pause_mean_s": ("audio_feature_pause_mean_s", "Average detected pause", "s"),
        "pause_ratio": ("audio_feature_pause_ratio", "Within-speech pause ratio", "ratio"),
        "f0_std_semitones": ("audio_feature_f0_std_semitones", "Pitch variation", "semitones"),
        "energy_std_db": ("audio_feature_energy_std_db", "Energy variation", "dB"),
    },
    "facial": {
        "eye_contact_ratio": ("facial_feature_eye_contact_ratio", "Camera-facing gaze proxy", "ratio"),
        "gaze_variability": ("facial_feature_gaze_variability", "Gaze variability", "relative"),
        "yaw_std_deg": ("facial_feature_yaw_std_deg", "Head yaw variation", "deg"),
        "pitch_std_deg": ("facial_feature_pitch_std_deg", "Head pitch variation", "deg"),
    },
    "posture": {
        "shoulder_instability": ("posture_feature_shoulder_instability", "Shoulder movement variation", "relative"),
        "shoulder_tilt_deg": ("posture_feature_shoulder_tilt_deg", "Shoulder tilt", "deg"),
        "torso_lean_deg": ("posture_feature_torso_lean_deg", "Torso lean", "deg"),
        "head_tilt_abs": ("posture_feature_head_tilt_abs", "Head tilt", "deg"),
        "movement_speed": ("posture_feature_movement_speed", "Upper-body movement speed", "relative/s"),
    },
}


def finite(value):
    try:
        value = float(value)
        return value if isfinite(value) else None
    except (TypeError, ValueError):
        return None


def metric_value(row, mode, key):
    value = finite(row.get(SPECS[mode][key][0]))
    if value is None:
        return None
    if mode == "audio":
        # A rate from a nearly silent window is not meaningful. ASR features
        # are estimates and must not be interpreted as exact counts.
        span = finite(row.get("audio_feature_speech_span_s"))
        if span is None or span < 3 or row.get("audio_status") in ("error", "window_too_short"):
            return None
        if key in ("speech_rate_wpm", "fillers_per_min"):
            words = finite(row.get("audio_feature_word_count"))
            if words is None or words <= 0:
                return None
        if key == "speech_rate_wpm" and not 0 < value <= 500:
            return None
    elif mode == "facial":
        if (finite(row.get("facial_detection_rate")) or 0) < 0.8:
            return None
        # New recordings include sample counts. Do not interpret the standard
        # deviation of only a handful of landmarks as reliable head/gaze behavior.
        # Older archived rows lack these optional counts.
        face_count = finite(row.get("facial_valid_frames"))
        count_key = {"eye_contact_ratio":"facial_valid_frames",
                     "gaze_variability":"facial_gaze_frames",
                     "yaw_std_deg":"facial_yaw_frames",
                     "pitch_std_deg":"facial_pitch_frames"}.get(key)
        feature_count = finite(row.get(count_key)) if count_key else None
        if face_count is not None and (face_count < 20 or feature_count is None
                                      or feature_count < 20 or feature_count < .8*face_count):
            return None
    elif mode == "posture":
        if (finite(row.get("posture_detection_rate")) or 0) < 0.8:
            return None
    if SPECS[mode][key][2] == "ratio" and not 0 <= value <= 1:
        return None
    return value


def summarize(rows, audio_rows=None):
    """Median of valid equal-length windows, never a sum over overlapping windows."""
    result = {}
    for mode, specs in SPECS.items():
        source = audio_rows if mode == "audio" and audio_rows is not None else rows
        result[mode] = {}
        for key, (_, label, unit) in specs.items():
            values = [v for row in source if (v := metric_value(row, mode, key)) is not None]
            result[mode][key] = {
                "label": label, "unit": unit, "value": round(median(values), 4) if values else None,
                "valid_windows": len(values), "total_windows": len(source),
                "statistic": "median of valid analysis windows",
            }
    return {"version": VERSION, "modalities": result}


def baseline_usable(summary):
    return bool(summary and summary.get("version") == VERSION and any(
        m.get("valid_windows", 0) >= 3 and m.get("valid_windows", 0) >= .5*m.get("total_windows", 0) and m.get("value") is not None
        for modality in summary.get("modalities", {}).values() for m in modality.values()
    ))


def compare(current, baseline):
    if not baseline or baseline.get("version") != current.get("version"):
        return {}
    result = {}
    for mode, specs in current.get("modalities", {}).items():
        for key, m in specs.items():
            ref = baseline.get("modalities", {}).get(mode, {}).get(key, {})
            a, b = finite(m.get("value")), finite(ref.get("value"))
            if (a is None or b is None or ref.get("valid_windows", 0) < 3
                    or ref.get("valid_windows",0) < .5*ref.get("total_windows",0)
                    or m.get("valid_windows",0) < .5*m.get("total_windows",0)):
                continue
            result[f"{mode}.{key}"] = {
                "mode": mode, "key": key, "label": m["label"], "unit": m["unit"],
                "current": a, "baseline": b, "difference": round(a-b, 4),
            }
    return result
