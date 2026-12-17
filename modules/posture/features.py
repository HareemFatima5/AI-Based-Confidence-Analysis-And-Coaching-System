
import numpy as np

from common import wrap_angle_90


NOSE = 0
L_EYE = 2
R_EYE = 5
L_SHOULDER = 11
R_SHOULDER = 12
L_WRIST = 15
R_WRIST = 16
L_HIP = 23
R_HIP = 24


def _validate_landmarks(lm):
    lm = np.asarray(lm, dtype=float)

    if lm.ndim != 3 or lm.shape[1] < 33 or lm.shape[2] < 4:
        raise ValueError(
            "Landmarks must have shape (n_frames, 33, 4)."
        )

    return lm


def _safe_divide(numerator, denominator):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)

    result = np.full(
        np.broadcast_shapes(
            numerator.shape,
            denominator.shape
        ),
        np.nan,
        dtype=float
    )

    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (np.abs(denominator) > 1e-9)
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=valid
    )

    return result


def shoulder_span(lm):
    lm = _validate_landmarks(lm)

    difference = (
        lm[:, L_SHOULDER, :2]
        - lm[:, R_SHOULDER, :2]
    )

    return np.sqrt(
        np.sum(difference ** 2, axis=1)
    )


def shoulder_center(lm):
    lm = _validate_landmarks(lm)

    return (
        lm[:, L_SHOULDER, :2]
        + lm[:, R_SHOULDER, :2]
    ) / 2.0


def hip_center(lm):
    lm = _validate_landmarks(lm)

    return (
        lm[:, L_HIP, :2]
        + lm[:, R_HIP, :2]
    ) / 2.0


def eye_center(lm):
    lm = _validate_landmarks(lm)

    return (
        lm[:, L_EYE, :2]
        + lm[:, R_EYE, :2]
    ) / 2.0


def shoulder_tilt_deg(lm):
    lm = _validate_landmarks(lm)

    difference = (
        lm[:, L_SHOULDER, :2]
        - lm[:, R_SHOULDER, :2]
    )

    angle = np.degrees(
        np.arctan2(
            difference[:, 1],
            difference[:, 0]
        )
    )

    return wrap_angle_90(angle)


def head_tilt_deg(lm):
    lm = _validate_landmarks(lm)

    difference = (
        lm[:, L_EYE, :2]
        - lm[:, R_EYE, :2]
    )

    angle = np.degrees(
        np.arctan2(
            difference[:, 1],
            difference[:, 0]
        )
    )

    return wrap_angle_90(angle)


def torso_lean_deg(lm):
    lm = _validate_landmarks(lm)

    vector = (
        shoulder_center(lm)
        - hip_center(lm)
    )

    return np.degrees(
        np.arctan2(
            vector[:, 0],
            -vector[:, 1]
        )
    )


def hips_visible(lm, thr):
    lm = _validate_landmarks(lm)

    if not 0 <= thr <= 1:
        raise ValueError(
            "Hip visibility threshold must be between 0 and 1."
        )

    left_visibility = lm[:, L_HIP, 3]
    right_visibility = lm[:, R_HIP, 3]

    return (
        np.isfinite(left_visibility)
        & np.isfinite(right_visibility)
        & (left_visibility >= thr)
        & (right_visibility >= thr)
    )


def upper_body_frame_features(lm):
    lm = _validate_landmarks(lm)

    span = shoulder_span(lm)
    shoulder_midpoint = shoulder_center(lm)
    eyes_midpoint = eye_center(lm)

    eye_difference = (
        lm[:, L_EYE, :2]
        - lm[:, R_EYE, :2]
    )

    eye_distance = np.sqrt(
        np.sum(eye_difference ** 2, axis=1)
    )

    shoulder_y_difference = np.abs(
        lm[:, L_SHOULDER, 1]
        - lm[:, R_SHOULDER, 1]
    )

    eye_shoulder_ratio = _safe_divide(
        eyes_midpoint[:, 1] - shoulder_midpoint[:, 1],
        span
    )

    eye_distance_ratio = _safe_divide(
        eye_distance,
        span
    )

    nose_offset = (
        lm[:, NOSE, 0]
        - eyes_midpoint[:, 0]
    )

    features = {
        "eye_shoulder_y_ratio": eye_shoulder_ratio,
        "shoulder_y_diff": shoulder_y_difference,
        "nose_eye_center_offset_x": nose_offset,
        "shoulder_span": span,
        "eye_distance": eye_distance,
        "head_tilt_angle": head_tilt_deg(lm),
        "eye_distance_ratio": eye_distance_ratio,
        "shoulder_slope": shoulder_y_difference
    }

    for name, values in features.items():
        features[name] = np.asarray(
            values,
            dtype=float
        )

        features[name][
            ~np.isfinite(features[name])
        ] = np.nan

    return features


def frame_feature_matrix(lm, names):
    lm = _validate_landmarks(lm)

    features = upper_body_frame_features(lm)

    missing = [
        name for name in names
        if name not in features
    ]

    if missing:
        raise ValueError(
            f"Unknown frame feature names: {missing}"
        )

    if len(names) == 0:
        return np.empty((len(lm), 0), dtype=float)

    return np.column_stack([
        features[name]
        for name in names
    ])


def segment_features(
    t,
    lm,
    detected,
    hip_ok,
    expected_frames,
    cfg
):
    t = np.asarray(t, dtype=float)
    lm = _validate_landmarks(lm)

    detected = np.asarray(
        detected,
        dtype=bool
    )

    hip_ok = np.asarray(
        hip_ok,
        dtype=bool
    )

    if not (
        len(t) == len(lm)
        == len(detected)
        == len(hip_ok)
    ):
        raise ValueError(
            "t, lm, detected and hip_ok must have equal lengths."
        )

    if not np.isfinite(t).all():
        raise ValueError(
            "Frame timestamps contain non-finite values."
        )

    if len(t) > 1 and np.any(np.diff(t) < 0):
        raise ValueError(
            "Frame timestamps must be in chronological order."
        )

    expected_frames = int(expected_frames)

    if expected_frames < 0:
        raise ValueError(
            "expected_frames cannot be negative."
        )

    feature_names = cfg["video_feature_names"]

    result = {
        "n_frames": 0,
        "detection_rate": 0.0
    }

    for name in feature_names:
        result[name] = np.nan

    finite_landmarks = (
        np.isfinite(lm).all(axis=(1, 2))
        if len(lm)
        else np.zeros(0, dtype=bool)
    )

    valid = detected & finite_landmarks

    n_frames = int(valid.sum())

    detection_rate = (
        n_frames / expected_frames
        if expected_frames > 0
        else 0.0
    )

    result["n_frames"] = n_frames
    result["detection_rate"] = float(detection_rate)

    if n_frames < 2:
        return result

    selected_times = t[valid]
    selected_landmarks = lm[valid]
    selected_hip_visibility = hip_ok[valid]

    span = shoulder_span(selected_landmarks)

    valid_span = (
        np.isfinite(span)
        & (span > 1e-9)
    )

    if valid_span.sum() < 2:
        return result

    selected_landmarks = selected_landmarks[valid_span]
    selected_times = selected_times[valid_span]
    selected_hip_visibility = selected_hip_visibility[valid_span]
    span = span[valid_span]

    if len(selected_times) < 2:
        return result

    span_mean = float(np.mean(span))

    if not np.isfinite(span_mean) or span_mean <= 1e-9:
        return result

    shoulder_midpoint = shoulder_center(
        selected_landmarks
    )

    normalized_center = shoulder_midpoint / span_mean

    result["shoulder_instability"] = float(
        np.sqrt(
            np.var(normalized_center[:, 0])
            + np.var(normalized_center[:, 1])
        )
    )

    shoulder_angles = shoulder_tilt_deg(
        selected_landmarks
    )

    valid_angles = np.isfinite(shoulder_angles)

    if valid_angles.any():
        result["shoulder_tilt_deg"] = float(
            np.mean(
                np.abs(shoulder_angles[valid_angles])
            )
        )

    time_difference = np.diff(selected_times)

    position_difference = np.diff(
        normalized_center,
        axis=0
    )

    movement_distance = np.sqrt(
        np.sum(position_difference ** 2, axis=1)
    )

    max_gap = (
        3.0 / float(cfg["analysis_fps"])
    )

    valid_movement = (
        (time_difference > 0)
        & (time_difference <= max_gap)
        & np.isfinite(movement_distance)
    )

    if valid_movement.any():
        speeds = (
            movement_distance[valid_movement]
            / time_difference[valid_movement]
        )

        result["movement_speed"] = float(
            np.mean(speeds)
        )

    nose_y = selected_landmarks[:, NOSE, 1]
    shoulder_y = shoulder_midpoint[:, 1]

    head_height = _safe_divide(
        shoulder_y - nose_y,
        span
    )

    valid_head_height = np.isfinite(head_height)

    if valid_head_height.any():
        result["head_height_ratio"] = float(
            np.mean(head_height[valid_head_height])
        )

    hip_fraction = float(
        selected_hip_visibility.mean()
    )

    minimum_hip_fraction = float(
        cfg["hip_visible_fraction_min"]
    )

    if hip_fraction >= minimum_hip_fraction:
        torso_angles = torso_lean_deg(
            selected_landmarks[selected_hip_visibility]
        )

        valid_torso_angles = np.isfinite(torso_angles)

        if valid_torso_angles.any():
            result["torso_lean_deg"] = float(
                np.mean(
                    np.abs(
                        torso_angles[valid_torso_angles]
                    )
                )
            )

    return result
