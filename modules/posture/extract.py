
import os
import urllib.request

import numpy as np
import pandas as pd
import cv2

from common import load_config, resolve
from features import (
    segment_features,
    hips_visible,
    L_SHOULDER,
    R_SHOULDER,
    frame_feature_matrix
)


def visibility_threshold(cfg, key="shoulder_visibility_threshold"):
    value = float(
        cfg.get(key, cfg.get("hip_visibility_threshold", 0.5))
    )

    if not 0 <= value <= 1:
        raise ValueError(f"{key} must be between 0 and 1.")

    return value


def ensure_pose_model(cfg):
    model_path = resolve(cfg, cfg["pose_model_path"])

    if os.path.isfile(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    model_url = cfg.get("pose_model_url")

    if not model_url:
        raise ValueError(
            "pose_model_url is missing from config.yaml."
        )

    os.makedirs(
        os.path.dirname(model_path) or ".",
        exist_ok=True
    )

    temporary_path = model_path + ".download"

    try:
        print("Downloading MediaPipe pose model...")

        urllib.request.urlretrieve(
            model_url,
            temporary_path
        )

        if (
            not os.path.isfile(temporary_path)
            or os.path.getsize(temporary_path) == 0
        ):
            raise RuntimeError("Downloaded pose model is empty.")

        os.replace(temporary_path, model_path)

        print("Pose model downloaded successfully.")

    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise

    return model_path


def create_landmarker(cfg, use_gpu=False):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = ensure_pose_model(cfg)

    delegate = (
        mp_python.BaseOptions.Delegate.GPU
        if use_gpu
        else mp_python.BaseOptions.Delegate.CPU
    )

    base_options = mp_python.BaseOptions(
        model_asset_path=model_path,
        delegate=delegate
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    try:
        return vision.PoseLandmarker.create_from_options(options)

    except Exception:
        if not use_gpu:
            raise

        print(
            "MediaPipe GPU initialization failed. "
            "Trying CPU instead."
        )

        cpu_options = mp_python.BaseOptions(
            model_asset_path=model_path,
            delegate=mp_python.BaseOptions.Delegate.CPU
        )

        options = vision.PoseLandmarkerOptions(
            base_options=cpu_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        return vision.PoseLandmarker.create_from_options(options)


def detect_video(
    video_path,
    cfg,
    use_gpu=False,
    max_seconds=None
):
    import mediapipe as mp

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    analysis_fps = float(cfg["analysis_fps"])

    if not np.isfinite(analysis_fps) or analysis_fps <= 0:
        raise ValueError("analysis_fps must be a positive number.")

    if max_seconds is not None:
        max_seconds = float(max_seconds)

        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be a positive number.")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")

    landmarker = None

    times = []
    landmarks = []
    detections = []

    fps = 30.0
    duration = 0.0

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))

        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration = (
            total_frames / fps
            if total_frames > 0
            else 0.0
        )

        step_s = 1.0 / analysis_fps

        landmarker = create_landmarker(
            cfg,
            use_gpu=use_gpu
        )

        next_sample_time = 0.0
        frame_index = 0
        last_timestamp = -1

        while True:
            grabbed = cap.grab()

            if not grabbed:
                break

            current_time = frame_index / fps
            frame_index += 1

            if (
                max_seconds is not None
                and current_time > max_seconds
            ):
                break

            if current_time + 1e-9 < next_sample_time:
                continue

            retrieved, frame = cap.retrieve()

            if not retrieved or frame is None:
                continue

            next_sample_time += step_s

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(round(current_time * 1000))

            if timestamp <= last_timestamp:
                timestamp = last_timestamp + 1

            last_timestamp = timestamp

            result = landmarker.detect_for_video(
                image,
                timestamp
            )

            times.append(current_time)

            if (
                result.pose_landmarks
                and len(result.pose_landmarks[0]) >= 33
            ):
                pose = np.asarray(
                    [
                        [
                            point.x,
                            point.y,
                            point.z,
                            point.visibility
                        ]
                        for point in result.pose_landmarks[0][:33]
                    ],
                    dtype=float
                )

                landmarks.append(pose)
                detections.append(True)

            else:
                landmarks.append(
                    np.full((33, 4), np.nan, dtype=float)
                )

                detections.append(False)

    finally:
        cap.release()

        if landmarker is not None:
            landmarker.close()

    times = np.asarray(times, dtype=float)

    landmarks = np.asarray(
        landmarks,
        dtype=float
    ).reshape(-1, 33, 4)

    detections = np.asarray(
        detections,
        dtype=bool
    )

    actual_duration = max(
        duration,
        float(times[-1]) if len(times) else 0.0
    )

    metadata = {
        "fps": float(fps),
        "duration_s": float(actual_duration),
        "n_sampled": int(len(times))
    }

    return times, landmarks, detections, metadata


def shoulders_ok(lm, thr=0.5):
    lm = np.asarray(lm, dtype=float)

    if lm.ndim != 3 or lm.shape[1] < 33 or lm.shape[2] < 4:
        raise ValueError(
            "Landmarks must have shape (n_frames, 33, 4)."
        )

    if not 0 <= thr <= 1:
        raise ValueError(
            "Shoulder visibility threshold must be between 0 and 1."
        )

    if len(lm) == 0:
        return np.zeros(0, dtype=bool)

    left_visibility = lm[:, L_SHOULDER, 3]
    right_visibility = lm[:, R_SHOULDER, 3]

    return (
        np.isfinite(left_visibility)
        & np.isfinite(right_visibility)
        & (left_visibility >= thr)
        & (right_visibility >= thr)
    )


def frame_table(
    participant,
    kind,
    times,
    lms,
    det,
    cfg
):
    times = np.asarray(times, dtype=float)
    lms = np.asarray(lms, dtype=float)
    det = np.asarray(det, dtype=bool)

    if len(times) != len(lms) or len(times) != len(det):
        raise ValueError(
            "times, landmarks and detections must have equal lengths."
        )

    hip_threshold = visibility_threshold(
        cfg,
        "hip_visibility_threshold"
    )

    shoulder_threshold = visibility_threshold(
        cfg,
        "shoulder_visibility_threshold"
    )

    hip = np.zeros(len(times), dtype=bool)
    shoulder = np.zeros(len(times), dtype=bool)

    if len(times):
        valid = (
            det
            & np.isfinite(lms).all(axis=(1, 2))
        )

        if valid.any():
            hip[valid] = hips_visible(
                lms[valid],
                hip_threshold
            )

            shoulder[valid] = shoulders_ok(
                lms[valid],
                shoulder_threshold
            )

    return pd.DataFrame({
        "participant": participant,
        "video": kind,
        "t_s": times,
        "detected": det,
        "shoulders_visible": shoulder,
        "hips_visible": hip
    })


def build_segment_rows(
    participant,
    kind,
    times,
    lms,
    det,
    meta,
    seg_df,
    cfg,
    model=None,
    feature_names=None
):
    """
    Analyse one complete interview as a single recording.

    The old seg_df argument is retained for compatibility with
    existing scripts, but it is no longer used.

    Internal time windows are handled by window_features.py.
    This function does not divide an interview into questions.
    """

    if str(kind).strip().lower() == "relaxed":
        return []

    times = np.asarray(times, dtype=float)
    lms = np.asarray(lms, dtype=float)
    det = np.asarray(det, dtype=bool)

    if len(times) != len(lms) or len(times) != len(det):
        raise ValueError(
            "times, landmarks and detections must have equal lengths."
        )

    if lms.ndim != 3 or lms.shape[1:] != (33, 4):
        raise ValueError(
            "Landmarks must have shape (n_frames, 33, 4)."
        )

    analysis_fps = float(cfg["analysis_fps"])
    min_segment_s = float(cfg["min_segment_s"])
    detection_threshold = float(cfg["detection_threshold"])

    if not np.isfinite(analysis_fps) or analysis_fps <= 0:
        raise ValueError("analysis_fps must be positive.")

    if not np.isfinite(min_segment_s) or min_segment_s < 0:
        raise ValueError("min_segment_s cannot be negative.")

    if not 0 <= detection_threshold <= 1:
        raise ValueError(
            "detection_threshold must be between 0 and 1."
        )

    duration = float(meta.get("duration_s", 0.0))

    if not np.isfinite(duration) or duration < 0:
        raise ValueError("Invalid video duration.")

    hip_threshold = visibility_threshold(
        cfg,
        "hip_visibility_threshold"
    )

    shoulder_threshold = visibility_threshold(
        cfg,
        "shoulder_visibility_threshold"
    )

    finite_landmarks = (
        np.isfinite(lms).all(axis=(1, 2))
        if len(times)
        else np.zeros(0, dtype=bool)
    )

    valid_detection = det & finite_landmarks

    shoulder_visible = np.zeros(
        len(times),
        dtype=bool
    )

    hip_visible = np.zeros(
        len(times),
        dtype=bool
    )

    if valid_detection.any():
        shoulder_visible[valid_detection] = shoulders_ok(
            lms[valid_detection],
            shoulder_threshold
        )

        hip_visible[valid_detection] = hips_visible(
            lms[valid_detection],
            hip_threshold
        )

    usable_frames = (
        valid_detection
        & shoulder_visible
    )

    start = 0.0
    end = duration

    if len(times):
        end = max(
            end,
            float(times[-1])
        )

    mask = (
        (times >= start)
        & (times <= end)
    )

    segment_duration = max(end - start, 0.0)

    expected_frames = int(
        np.floor(segment_duration * analysis_fps)
    )

    notes = []

    if mask.sum() == 0:
        result = {
            feature: np.nan
            for feature in cfg["video_feature_names"]
        }

        result.update({
            "n_frames": 0,
            "detection_rate": 0.0
        })

        notes.append("no_frames")

    else:
        result = segment_features(
            times[mask],
            lms[mask],
            usable_frames[mask],
            hip_visible[mask],
            max(expected_frames, 1),
            cfg
        )

    detection_rate = float(
        result.get("detection_rate", 0.0)
    )

    frame_count = int(
        result.get("n_frames", 0)
    )

    short = segment_duration < min_segment_s

    usable = (
        detection_rate >= detection_threshold
        and not short
        and frame_count >= 2
    )

    if short:
        notes.append("short")

    if detection_rate < detection_threshold:
        notes.append("low_detection")

    if (
        np.isnan(result.get("torso_lean_deg", np.nan))
        and frame_count >= 2
    ):
        notes.append("torso_lean_empty_hips_hidden")

    posture_probability = np.nan

    if (
        model is not None
        and frame_count >= 2
        and feature_names is not None
    ):
        selected_frames = mask & usable_frames

        if selected_frames.any():
            X = frame_feature_matrix(
                lms[selected_frames],
                feature_names
            )

            finite_rows = np.isfinite(X).all(axis=1)

            if finite_rows.any():
                model_classes = getattr(
                    model,
                    "classes_",
                    None
                )

                if (
                    model_classes is None
                    and hasattr(model, "named_steps")
                ):
                    final_estimator = model.named_steps.get("clf")

                    if final_estimator is not None:
                        model_classes = getattr(
                            final_estimator,
                            "classes_",
                            None
                        )

                if model_classes is not None:
                    model_classes = list(model_classes)

                    if "Confident" in model_classes:
                        class_index = model_classes.index("Confident")

                        probabilities = model.predict_proba(
                            X[finite_rows]
                        )

                        posture_probability = float(
                            probabilities[:, class_index].mean()
                        )

    row = {
        "participant": participant,
        "segment": "full_interview",
        "usable": bool(usable),
        "duration_s": round(segment_duration, 3),
        "n_frames": frame_count,
        "detection_rate": round(detection_rate, 4),
        "short": bool(short),
        "shoulder_instability": result.get(
            "shoulder_instability",
            np.nan
        ),
        "shoulder_tilt_deg": result.get(
            "shoulder_tilt_deg",
            np.nan
        ),
        "torso_lean_deg": result.get(
            "torso_lean_deg",
            np.nan
        ),
        "movement_speed": result.get(
            "movement_speed",
            np.nan
        ),
        "head_height_ratio": result.get(
            "head_height_ratio",
            np.nan
        ),
        "posture_prob": posture_probability,
        "module_version": cfg["module_version"],
        "note": ";".join(notes)
    }

    return [row]
