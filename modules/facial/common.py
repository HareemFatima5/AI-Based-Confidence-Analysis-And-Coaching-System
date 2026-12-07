"""Shared Face Landmarker video helpers for modules.facial."""
from __future__ import annotations
import csv
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SEGMENT_NAMES = ("relaxed", "B1", "B2", "B3", "B4")


def create_landmarker(blendshapes=False):
    if not MODEL_PATH.is_file():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=blendshapes,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_video(video_path, analysis_fps=10, blendshapes=False):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(str(video_path))
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / source_fps if total > 0 and source_fps > 0 else 0.0
    landmarker = create_landmarker(blendshapes)
    frames, next_t, index, last_ts = [], 0.0, 0, -1
    try:
        while cap.grab():
            t = index / source_fps
            index += 1
            if t + 1e-9 < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            next_t += 1.0 / analysis_fps
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamp = int(round(t * 1000))
            if timestamp <= last_ts:
                timestamp = last_ts + 1
            last_ts = timestamp
            result = landmarker.detect_for_video(image, timestamp)
            detected = bool(result.face_landmarks)
            landmarks, actions = None, {}
            if detected:
                landmarks = np.asarray([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=float)
                if blendshapes and result.face_blendshapes:
                    actions = {item.category_name: float(item.score) for item in result.face_blendshapes[0]}
            frames.append({"t_s": t, "detected": detected, "landmarks": landmarks,
                           "actions": actions, "width": w, "height": h})
    finally:
        cap.release()
        landmarker.close()
    return frames, {"fps": source_fps, "duration_s": duration}


def load_segments(path, video_dir, max_segment_s=75):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"participant", "segment", "start_s", "end_s"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"segments CSV must contain {', '.join(sorted(required))}")
    grouped = {}
    for row in rows:
        participant, segment = row["participant"].strip(), row["segment"].strip()
        if segment not in SEGMENT_NAMES:
            raise ValueError(f"Unexpected segment {segment!r} for {participant}")
        if not (row.get("start_s") or "").strip():
            raise ValueError(f"Set start_s for {participant}/{segment}")
        row["participant"], row["segment"] = participant, segment
        start = float(row["start_s"])
        end_text = (row.get("end_s") or "").strip()
        end = float(end_text) if end_text else (None if segment == "relaxed" else start + max_segment_s)
        row["_start_s"], row["_end_s"] = start, end
        source = (row.get("source_file") or row.get("file") or "").strip()
        if source:
            video = Path(source)
            if not video.is_absolute():
                video = Path(video_dir) / video
        else:
            suffix = "relaxed" if segment == "relaxed" else "interview"
            video = Path(video_dir) / f"{participant}_{suffix}.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"Missing video for {participant}/{segment}: {video}")
        grouped.setdefault(video.resolve(), []).append(row)
    for participant in {r["participant"] for r in rows}:
        names = [r["segment"] for r in rows if r["participant"] == participant]
        if len(names) != len(set(names)) or set(names) != set(SEGMENT_NAMES):
            raise ValueError(f"{participant} must have one row for each {SEGMENT_NAMES}; got {names}")
    return grouped


def select_segment(frames, meta, row):
    start, end = row["_start_s"], row["_end_s"]
    end = min(end, meta["duration_s"]) if end is not None else meta["duration_s"]
    return [frame for frame in frames if start <= frame["t_s"] < end], max(0.0, end - start)


def write_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})
