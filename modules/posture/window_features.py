
import numpy as np

from features import (
    upper_body_frame_features,
    segment_features,
    hips_visible,
    frame_feature_matrix,
    NOSE,
)
from extract import shoulders_ok


EXTRA_FEATURES = [
    "head_motion",
    "head_tilt_abs",
    "nose_offset_abs",
    "eye_shoulder_ratio_mean",
    "eye_shoulder_ratio_std",
]

CD_FEATURES = [
    "cd_p_low",
    "cd_p_neutral",
    "cd_p_confident",
]


def base_feature_names(cfg):
    return list(cfg["video_feature_names"]) + EXTRA_FEATURES


def all_feature_names(cfg):
    return base_feature_names(cfg) + CD_FEATURES


def empty_row(cfg):
    return {
        name: np.nan
        for name in all_feature_names(cfg)
    }


def safe_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(np.mean(values))


def safe_std(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(np.std(values))


def window_feature_row(
    t,
    lm,
    cfg,
    cd_model=None,
    cd_features=None,
):
    t = np.asarray(t, dtype=float)
    lm = np.asarray(lm, dtype=float)

    n = len(t)
    row = empty_row(cfg)

    if n < 2:
        return row

    hip_ok = hips_visible(
        lm,
        cfg["hip_visibility_threshold"],
    )

    base = segment_features(
        t,
        lm,
        np.ones(n, dtype=bool),
        hip_ok,
        n,
        cfg,
    )

    for name in cfg["video_feature_names"]:
        row[name] = base.get(name, np.nan)

    ub = upper_body_frame_features(lm)

    span = np.asarray(
        ub["shoulder_span"],
        dtype=float,
    )

    safe_span = np.where(
        np.isfinite(span) & (span > 1e-6),
        span,
        np.nan,
    )

    mean_span = safe_mean(safe_span)

    if np.isfinite(mean_span) and mean_span > 1e-6:
        nose = lm[:, NOSE, :2] / mean_span

        dt = np.diff(t)

        max_gap = 3.0 / cfg["analysis_fps"]

        valid_dt = (
            np.isfinite(dt)
            & (dt > 0)
            & (dt <= max_gap)
        )

        if valid_dt.any():
            step = np.sqrt(
                np.sum(
                    np.diff(nose, axis=0) ** 2,
                    axis=1,
                )
            )

            speed = step[valid_dt] / dt[valid_dt]

            row["head_motion"] = safe_mean(speed)

    row["head_tilt_abs"] = safe_mean(
        np.abs(ub["head_tilt_angle"])
    )

    nose_offset = (
        np.abs(ub["nose_eye_center_offset_x"])
        / safe_span
    )

    row["nose_offset_abs"] = safe_mean(nose_offset)

    esr = np.asarray(
        ub["eye_shoulder_y_ratio"],
        dtype=float,
    )

    row["eye_shoulder_ratio_mean"] = safe_mean(esr)
    row["eye_shoulder_ratio_std"] = safe_std(esr)

    if cd_model is not None and cd_features is not None:
        X = frame_feature_matrix(
            lm,
            cd_features,
        )

        good = np.isfinite(X).all(axis=1)

        if good.any():
            probabilities = cd_model.predict_proba(
                X[good]
            )

            probabilities = np.asarray(
                probabilities,
                dtype=float,
            )

            model_classes = list(cd_model.classes_)

            for class_name, column in [
                ("Low", "cd_p_low"),
                ("Neutral", "cd_p_neutral"),
                ("Confident", "cd_p_confident"),
            ]:
                if class_name in model_classes:
                    index = model_classes.index(class_name)

                    row[column] = float(
                        np.mean(probabilities[:, index])
                    )

    for name, value in row.items():
        if not np.isfinite(value):
            row[name] = np.nan

    return row


def inside_mask(times, intervals):
    times = np.asarray(times, dtype=float)

    if intervals is None:
        return np.ones(
            len(times),
            dtype=bool,
        )

    mask = np.zeros(
        len(times),
        dtype=bool,
    )

    for start, end in intervals:
        mask |= (
            (times >= start)
            & (times < end)
        )

    return mask


def make_windows(
    times,
    lms,
    det,
    intervals,
    cfg,
    cd_model=None,
    cd_features=None,
    window_s=None,
    stride_s=None,
):
    own = cfg["own"]

    window_s = (
        own["window_s"]
        if window_s is None
        else window_s
    )

    stride_s = (
        own["stride_s"]
        if stride_s is None
        else stride_s
    )

    fps = cfg["analysis_fps"]

    times = np.asarray(times, dtype=float)
    lms = np.asarray(lms, dtype=float)
    det = np.asarray(det, dtype=bool)

    if len(times) == 0:
        return []

    if len(times) != len(lms) or len(times) != len(det):
        raise ValueError(
            "times, landmarks, and detection arrays "
            "must have the same length"
        )

    if window_s <= 0 or stride_s <= 0:
        raise ValueError(
            "window_s and stride_s must be positive"
        )

    shoulder_visible = shoulders_ok(
        np.nan_to_num(
            lms,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
        cfg.get(
            "shoulder_visibility_threshold",
            cfg["hip_visibility_threshold"],
        ),
    )

    use = det & shoulder_visible

    inside = inside_mask(
        times,
        intervals,
    )

    duration = float(times[-1]) + 1.0 / fps

    starts = np.arange(
        0.0,
        max(duration - window_s, 0.0) + 1e-9,
        stride_s,
    )

    rows = []

    for window_start in starts:
        window_end = window_start + window_s

        in_window = (
            (times >= window_start)
            & (times < window_end)
        )

        n_in = int(
            (in_window & inside).sum()
        )

        selected = (
            in_window
            & inside
            & use
        )

        n_valid = int(selected.sum())

        coverage = (
            n_in / (window_s * fps)
        )

        detection_rate = (
            n_valid / n_in
            if n_in > 0
            else 0.0
        )

        valid = bool(
            coverage >= own["min_speech_coverage"]
            and detection_rate >= own["min_window_detection"]
            and n_valid >= own["min_window_frames"]
        )

        row = {
            "w_start": float(window_start),
            "w_end": float(window_end),
            "coverage": float(coverage),
            "detection_rate": float(detection_rate),
            "n_frames": n_valid,
            "valid": valid,
        }

        if valid:
            features = window_feature_row(
                times[selected],
                lms[selected],
                cfg,
                cd_model,
                cd_features,
            )

            row.update(features)

        else:
            row.update(empty_row(cfg))

        rows.append(row)

    return rows
