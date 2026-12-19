"""Experimental weighted late fusion of facial, posture and audio model scores.

No trained fusion classifier is used. Audio regression estimates are
experimental when the saved model has not passed validation.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "modules" / "posture"))

LEVELS = ("Low", "Neutral", "Confident")
DISPLAY = {"Low": "Low", "Neutral": "Medium", "Confident": "High"}
AUDIO_WEIGHT = 0.25
ALLOW_EXPERIMENTAL_AUDIO = os.getenv('ALLOW_EXPERIMENTAL_AUDIO', '0') == '1'
from modules.coaching.metrics import summarize, finite, SPECS



def ranked_feature_importance(model, names, limit=10):
    estimator = model
    while hasattr(estimator, "named_steps"):
        steps = list(estimator.named_steps.values())
        if not steps: break
        estimator = steps[-1]
    values = getattr(estimator, "feature_importances_", None)
    if values is None and hasattr(estimator, "coef_"):
        values = np.mean(np.abs(np.asarray(estimator.coef_, dtype=float)), axis=0)
    if values is None:
        return []
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != len(names):
        try:
            names = list(model[:-1].get_feature_names_out(names))
        except Exception:
            return []
    if len(values) != len(names):
        return []
    total = float(np.sum(np.abs(values)))
    if total <= 0:
        return []
    ranked = sorted(zip(names, np.abs(values) / total), key=lambda item: item[1], reverse=True)[:limit]
    return [{"feature": str(name), "importance": float(score)} for name, score in ranked]

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def restore_logistic_compat(model):
    """Restore the removed default attribute on models saved with sklearn >=1.8.

    The persisted facial/fusion LogisticRegression artifacts may have been
    serialized after scikit-learn removed ``multi_class``. The app pins 1.6.0
    for the posture imputer, where predict_proba still expects that attribute.
    ``auto`` preserves the old default behavior (binary OvR, multiclass
    multinomial) for these saved estimators.
    """
    from sklearn.linear_model import LogisticRegression

    pending = [model]
    seen = set()
    while pending:
        estimator = pending.pop()
        if estimator is None or id(estimator) in seen:
            continue
        seen.add(id(estimator))
        if isinstance(estimator, LogisticRegression) and not hasattr(estimator, "multi_class"):
            estimator.multi_class = "auto"
        named_steps = getattr(estimator, "named_steps", None)
        if named_steps:
            pending.extend(named_steps.values())
        steps = getattr(estimator, "steps", None)
        if steps:
            pending.extend(step for _, step in steps)
    return model


def audio_rating_levels(rating):
    """Map a 1..3 audio regression estimate to adjacent-class weights, not calibrated probabilities."""
    value = float(np.clip(rating, 1.0, 3.0))
    return {
        "Low": max(0.0, 2.0 - value),
        "Neutral": 1.0 - abs(value - 2.0),
        "Confident": max(0.0, value - 2.0),
    }


def analyze_audio_track(video: Path, rows, separate_audio: Path | None = None):
    """Extract 10-second audio windows and call the Audio module's saved regressor."""
    empty = {"status": "unavailable", "prediction": None, "level_scores": None,
             "model_status": None, "windows_used": 0, "weight": 0.0,
             "model_validated": False, "experimental": False,
             "eligible_for_validated_fusion": False, "out_of_range_features": [],
             "warning_summary": {},
             "score_mapping": "heuristic adjacent-class weights from 1=Low, 2=Medium, 3=High; not calibrated probabilities",
             "warnings": [], "reason": None, "audio_source": "separate_upload" if separate_audio else "video_track"}
    try:
        import imageio_ffmpeg
        import soundfile as sf

        audio_root = ROOT / "modules" / "Audio"
        for import_path in (audio_root, audio_root / "src"):
            resolved = str(import_path)
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
        from confidence_audio.inference import predict_audio, load_artifacts

        audio_model, audio_config, _load_error = load_artifacts()
        audio_importance = ranked_feature_importance(audio_model, audio_config.get("features", [])) if audio_model and audio_config else []
        empty["feature_importance"] = audio_importance
        empty["feature_importance_scope"] = "global model-level ranking; not a per-window causal explanation"
        with tempfile.TemporaryDirectory(prefix="conficoach_audio_") as tmp:
            tmp_dir = Path(tmp)
            wav_path = tmp_dir / "session_audio.wav"
            source_audio = separate_audio if separate_audio is not None else video
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                       "-nostdin", "-y", "-i", str(source_audio), "-vn", "-ac", "1", "-ar", "16000",
                       "-c:a", "pcm_s16le", str(wav_path)]
            proc = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
            if proc.returncode != 0 or not wav_path.is_file():
                details = (proc.stderr or "Video has no extractable audio track.").strip()
                raise RuntimeError(details[-300:])
            samples, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=False)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            # Separate recordings have their own clock and must not be fused with video.
            if separate_audio is not None:
                duration = len(samples) / sample_rate
                rows[:] = [{"w_start": float(start), "w_end": float(min(start + 10, duration))}
                           for start in np.arange(0, max(duration - 3, 0) + 1e-9, 5)
                           if min(start + 10, duration) - start >= 3]
            chunk_path = tmp_dir / "audio_window.wav"
            predictions, mapped, warnings, model_status = [], [], [], None
            range_diagnostics = []
            experimental_used = False
            for row in rows:
                start = max(0, int(float(row.get("w_start", 0)) * sample_rate))
                end = min(len(samples), int(float(row.get("w_end", 0)) * sample_rate))
                chunk = samples[start:end]
                if len(chunk) < int(3.0 * sample_rate):
                    row["audio_status"] = "window_too_short"
                    continue
                sf.write(str(chunk_path), chunk, sample_rate, subtype="PCM_16")
                audio_result = predict_audio(
                    chunk_path, allow_development_model=ALLOW_EXPERIMENTAL_AUDIO,
                    use_whisper=True)
                warnings.extend(audio_result.get("warnings", []))
                if audio_result.get("reason"):
                    warnings.append(audio_result["reason"])
                model_info = audio_result.get("model") or {}
                model_status = model_info.get("status") or model_status
                warnings.extend(audio_result.get("errors", []))
                status = audio_result.get("status", "no_prediction")
                row["audio_status"] = status
                row["audio_model_validated"] = bool(audio_result.get(
                    "model_validated", model_info.get("status") == "usable"))
                row["audio_experimental"] = status == "development"
                row["audio_eligible_for_validated_fusion"] = bool(
                    audio_result.get("eligible_for_validated_fusion", False))
                for name, value in audio_result.get("features", {}).items():
                    row[f"audio_feature_{name}"] = finite(value)
                for diagnostic in audio_result.get("out_of_range_features", []):
                    range_diagnostics.append({**diagnostic, "window": row.get("window"),
                                              "start_s": row.get("w_start"), "end_s": row.get("w_end")})
                score = audio_result.get("prediction")
                if score is None or not np.isfinite(float(score)):
                    continue
                if status not in ("ok", "development"):
                    continue
                if not ALLOW_EXPERIMENTAL_AUDIO and not row["audio_eligible_for_validated_fusion"]:
                    continue
                experimental_used = experimental_used or status == "development"
                level_scores = audio_rating_levels(score)
                predictions.append(float(score))
                mapped.append(level_scores)
                row["audio_status"] = audio_result.get("status", "development")
                row["audio_rating_1_to_3"] = float(score)
                row["audio_low"] = level_scores["Low"]
                row["audio_medium"] = level_scores["Neutral"]
                row["audio_high"] = level_scores["Confident"]
                if separate_audio is None and "fusion_low" in row:
                    row["visual_prediction"] = row.get("prediction")
                    for level, key in (("Low", "low"), ("Neutral", "medium"), ("Confident", "high")):
                        row[f"multimodal_{key}"] = (1.0 - AUDIO_WEIGHT) * float(row[f"fusion_{key}"]) + AUDIO_WEIGHT * level_scores[level]
                    # Timeline and session scores are experimental weighted late votes.
                    combined = {"Low": row["multimodal_low"], "Neutral": row["multimodal_medium"],
                                "Confident": row["multimodal_high"]}
                    combined_level = max(combined, key=combined.get)
                    row["prediction"] = DISPLAY[combined_level]
                    row["prediction_class"] = combined_level
                    row["fusion_validated"] = False
                    present = [name for name, key in (("facial", "facial_low"), ("posture", "posture_low"))
                               if row.get(key) is not None]
                    present.append("audio")
                    row["prediction_source"] = "+".join(present)

            unique_warnings = list(dict.fromkeys(warnings))
            empty.update({
                "warnings": unique_warnings,
                "out_of_range_features": range_diagnostics,
                "model_status": model_status,
                "model_validated": model_status == "usable",
                "warning_summary": {
                    "total_warning_occurrences": len(warnings),
                    "unique_warnings": len(unique_warnings),
                    "out_of_range_occurrences": len(range_diagnostics),
                    "affected_features": sorted({d["feature"] for d in range_diagnostics}),
                },
            })
            if not predictions:
                if any(finite(r.get("audio_feature_speech_span_s")) is not None for r in rows):
                    empty["status"] = "features_only"
                empty["reason"] = "Descriptive features may be available; no eligible audio confidence prediction."
                return empty
            means = {name: float(np.mean([d[name] for d in mapped])) for name in ("Low", "Neutral", "Confident")}
            return {**empty, "status": "development" if experimental_used or model_status != "usable" else "ok",
                    "experimental": experimental_used or model_status != "usable",
                    "weight": AUDIO_WEIGHT,
                    "prediction": float(np.mean(predictions)), "level_scores": means,
                    "model_status": model_status, "windows_used": len(predictions),
                    "reason": None,
                    "feature_importance": audio_importance,
                    "feature_importance_scope": "global model-level ranking; not a per-window causal explanation"}
    except Exception as exc:
        empty["reason"] = f"{type(exc).__name__}: {str(exc)[:250]}"
        return empty


def classifier_classes(model):
    if hasattr(model, "classes_"):
        return list(model.classes_)
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        return list(model.named_steps["classifier"].classes_)
    raise ValueError("Saved model does not expose classifier classes_.")


def class_text(value):
    return str(value).strip().lower()


def get_face_probability(model, meta, feature_row):
    columns = meta["feature_columns"]
    missing = [key for key in columns if key not in feature_row]
    if missing:
        raise ValueError(f"Facial feature inputs missing from extractor: {missing}")
    frame = pd.DataFrame([{key: feature_row[key] for key in columns}])
    probs = model.predict_proba(frame)[0]
    classes = classifier_classes(model)
    names = meta.get("class_names", {})
    p_confident = 0.0
    p_not = 0.0
    for raw_class, probability in zip(classes, probs):
        name = str(names.get(str(raw_class), "")).strip().lower()
        if not name:
            name = class_text(raw_class)
        if "confident" in name and "not" not in name:
            p_confident = float(probability)
        else:
            p_not = float(probability)
    return p_not, p_confident


def extract_face_frames(video: Path, fps: float):
    from modules.facial.common import detect_video
    from modules.facial.eye_gaze import extract_eye_gaze
    from modules.facial.facial_expressions import extract_facial_expressions
    from modules.facial.head_pose import extract_head_pose

    detected, _meta = detect_video(video, analysis_fps=fps, blendshapes=True)
    output = []
    for frame in detected:
        if not frame["detected"]:
            continue
        features = {}
        features.update(extract_eye_gaze(frame["landmarks"]))
        features.update(extract_head_pose(frame["landmarks"], frame["width"], frame["height"]))
        features.update(extract_facial_expressions(frame["actions"]))
        output.append({"t_s": float(frame["t_s"]), **features})
    return output, len(detected)


def face_window_probability(rows, model, meta):
    if not rows:
        return None
    p_not, p_yes = [], []
    for row in rows:
        if not all(finite(row.get(key)) is not None for key in meta["feature_columns"]):
            continue
        not_confident, confident = get_face_probability(model, meta, row)
        if finite(not_confident) is not None and finite(confident) is not None:
            p_not.append(not_confident)
            p_yes.append(confident)
    if not p_not:
        return None
    return {"p_not_confident": float(np.mean(p_not)),
            "p_confident": float(np.mean(p_yes)),
            "n_face_frames": len(p_not)}


def facial_measurements(rows):
    valid = [row for row in rows if finite(row.get("eye_contact_proxy")) is not None]
    result = {"facial_detection_rate": len(valid) / max(1, len(rows)), "facial_valid_frames": len(valid)}
    if not valid:
        return result
    result["facial_feature_eye_contact_ratio"] = float(np.mean([r["eye_contact_proxy"] for r in valid]))
    gazes = [[r["gaze_offset_x"], r["gaze_offset_y"]] for r in valid
             if all(finite(r.get(k)) is not None for k in ("gaze_offset_x", "gaze_offset_y"))]
    result["facial_gaze_frames"] = len(gazes)
    if gazes:
        g = np.asarray(gazes, dtype=float)
        result["facial_feature_gaze_variability"] = float(np.linalg.norm(g-g.mean(axis=0),axis=1).mean())
    for axis in ("yaw", "pitch"):
        vals = [v for r in valid if (v := finite(r.get(axis + "_deg"))) is not None]
        result[f"facial_{axis}_frames"] = len(vals)
        if vals:
            result[f"facial_feature_{axis}_std_deg"] = float(np.std(vals))
    return result



def extract_shared_frames(video: Path, cfg, use_gpu: bool):
    """Decode sampled video frames once and run both pose and face landmarkers on them."""
    import cv2
    import mediapipe as mp
    from extract import create_landmarker as create_pose_landmarker
    from modules.facial.common import create_landmarker as create_face_landmarker
    from modules.facial.eye_gaze import extract_eye_gaze
    from modules.facial.head_pose import extract_head_pose
    from modules.facial.facial_expressions import extract_facial_expressions

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(source_fps) or source_fps <= 0: source_fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / source_fps if total > 0 else 0.0
    fps = float(cfg["analysis_fps"])
    pose = create_pose_landmarker(cfg, use_gpu=use_gpu)
    face = create_face_landmarker(blendshapes=True)
    times, landmarks, detections, face_frames = [], [], [], []
    frame_index, next_time, last_ts = 0, 0.0, -1
    try:
        while cap.grab():
            t = frame_index / source_fps
            frame_index += 1
            if t + 1e-9 < next_time: continue
            ok, bgr = cap.retrieve()
            if not ok or bgr is None: continue
            next_time += 1.0 / fps
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(round(t * 1000))
            if ts <= last_ts: ts = last_ts + 1
            last_ts = ts
            pr = pose.detect_for_video(image, ts)
            times.append(t)
            if pr.pose_landmarks and len(pr.pose_landmarks[0]) >= 33:
                landmarks.append(np.asarray([[q.x,q.y,q.z,q.visibility] for q in pr.pose_landmarks[0][:33]], dtype=float))
                detections.append(True)
            else:
                landmarks.append(np.full((33,4), np.nan, dtype=float)); detections.append(False)
            fr = face.detect_for_video(image, ts)
            if fr.face_landmarks:
                points = np.asarray([[q.x,q.y,q.z] for q in fr.face_landmarks[0]], dtype=float)
                actions = {item.category_name: float(item.score) for item in fr.face_blendshapes[0]} if fr.face_blendshapes else {}
                features = {}
                features.update(extract_eye_gaze(points))
                features.update(extract_head_pose(points, w, h))
                features.update(extract_facial_expressions(actions))
                face_frames.append({"t_s": t, **features})
            else:
                face_frames.append({"t_s":t,"detected":False,"landmarks":None,"actions":{},"width":w,"height":h})
    finally:
        cap.release(); pose.close(); face.close()
    return np.asarray(times,dtype=float), np.asarray(landmarks,dtype=float), np.asarray(detections,dtype=bool), face_frames, len(times), {"fps":source_fps,"duration_s":duration}

def predict_video(video: Path, participant: str, out_dir: Path,
                  face_model_path: Path, face_meta_path: Path,
                  posture_model_dir: Path, face_weight: float, use_gpu: bool,
                  separate_audio: Path | None = None):
    from common import load_config
    from window_features import make_windows

    cfg = load_config()
    face_model = restore_logistic_compat(joblib.load(face_model_path))
    face_meta = read_json(face_meta_path)
    face_importance = ranked_feature_importance(face_model, face_meta.get("feature_columns", []))
    posture_model_path = posture_model_dir / "model.joblib"
    posture_meta_path = posture_model_dir / "model_meta.json"
    if not posture_model_path.is_file() or not posture_meta_path.is_file():
        raise FileNotFoundError(f"Posture model artifacts missing in {posture_model_dir}")
    posture_model = restore_logistic_compat(joblib.load(posture_model_path))
    posture_meta = read_json(posture_meta_path)
    posture_importance = ranked_feature_importance(posture_model, posture_meta.get("features", []))
    cd_features = posture_meta.get("features")
    if not cd_features:
        raise ValueError("ConfiDetect posture model metadata has no feature list.")
    if posture_meta.get("trained_on") != "ConfiDetect posture table":
        raise ValueError(
            "The selected posture model is not the ConfiDetect posture model. "
            "Expected modules/posture/models/posture_v0.1."
        )

    print("Decoding sampled frames once for posture and facial landmarks...", flush=True)
    times, landmarks, detected_pose, face_frames, face_sample_count, video_meta = extract_shared_frames(video, cfg, use_gpu)
    # The ConfiDetect Random Forest predicts from per-frame upper-body features;
    # make_windows averages those probabilities over each 10-second window.
    windows = make_windows(times, landmarks, detected_pose, None, cfg,
                           posture_model, cd_features)

    rows = []
    posture_features = posture_meta["features"]
    for index, window in enumerate(windows):
        start, end = float(window["w_start"]), float(window["w_end"])
        in_window = [row for row in face_frames if start <= row["t_s"] < end]
        measures = facial_measurements(in_window)
        measures["posture_detection_rate"] = finite(window.get("detection_rate"))
        for feature in SPECS["posture"]:
            measures[f"posture_feature_{feature}"] = finite(window.get(feature)) if window.get("valid") else None
        face_result = (face_window_probability(in_window, face_model, face_meta)
                       if measures["facial_detection_rate"] >= 0.8 and len(in_window) >= 20 else None)
        posture_result = None
        if bool(window.get("valid", False)):
            raw_posture = {
                "Low": window.get("cd_p_low"),
                "Neutral": window.get("cd_p_neutral"),
                "Confident": window.get("cd_p_confident"),
            }
            if all(value is not None and np.isfinite(float(value))
                   for value in raw_posture.values()):
                total = sum(float(value) for value in raw_posture.values())
                if total > 0:
                    posture_result = {key: float(value) / total
                                      for key, value in raw_posture.items()}

        # Binary facial model: its not-confident score cannot separate Low from
        # Medium, so divide that score evenly. Medium is still distinguished by
        # the three-class posture stream. This is an explicit, non-trained rule.
        facial_3class = None
        if face_result is not None:
            p_no = face_result["p_not_confident"]
            facial_3class = {"Low": 0.5 * p_no, "Neutral": 0.5 * p_no,
                             "Confident": face_result["p_confident"]}

        if posture_result is not None and facial_3class is not None:
            fused = {level: ((1.0 - face_weight) * posture_result[level]
                             + face_weight * facial_3class[level]) for level in LEVELS}
            source = "facial+posture"
        elif posture_result is not None:
            fused, source = posture_result.copy(), "posture_only_face_missing"
        elif facial_3class is not None:
            fused, source = facial_3class.copy(), "facial_only_posture_missing"
        else:
            rows.append({"window": index, "w_start": start, "w_end": end,
                         "status": "no_modality_prediction", **measures})
            continue

        total = sum(fused.values())
        fused = {key: value / total for key, value in fused.items()}
        pred = max(LEVELS, key=fused.get)
        rows.append({
            "window": index, "w_start": start, "w_end": end, **measures,
            "posture_valid": bool(window.get("valid", False)),
            "posture_low": posture_result["Low"] if posture_result else None,
            "posture_medium": posture_result["Neutral"] if posture_result else None,
            "posture_high": posture_result["Confident"] if posture_result else None,
            "facial_not_confident": face_result["p_not_confident"] if face_result else None,
            "facial_confident": face_result["p_confident"] if face_result else None,
            "facial_low": facial_3class["Low"] if facial_3class else None,
            "facial_medium": facial_3class["Neutral"] if facial_3class else None,
            "facial_high": facial_3class["Confident"] if facial_3class else None,
            "face_frames": face_result["n_face_frames"] if face_result else 0,
            "fusion_low": fused["Low"], "fusion_medium": fused["Neutral"],
            "fusion_high": fused["Confident"],
            "prediction": DISPLAY[pred], "prediction_class": pred,
            "prediction_source": source,
        })

    valid_rows = [row for row in rows if "fusion_low" in row]
    # Audio extraction and coaching can succeed without a visual prediction.
    audio_rows = [] if separate_audio is not None else rows
    audio_summary = analyze_audio_track(video, audio_rows, separate_audio)
    behavioral_metrics = summarize(rows, audio_rows)
    def average_stream_scores(rows, prefix):
        result = {}
        for level, suffix in (("Low", "low"), ("Neutral", "medium"), ("Confident", "high")):
            values = [float(r[f"{prefix}_{suffix}"]) for r in rows
                      if r.get(f"{prefix}_{suffix}") is not None
                      and np.isfinite(float(r[f"{prefix}_{suffix}"]))]
            result[level] = float(np.mean(values)) if values else None
        return result

    posture_scores = average_stream_scores(valid_rows, "posture")
    facial_scores = average_stream_scores(valid_rows, "facial")
    audio_levels = audio_summary.get("level_scores")
    available = {}
    if posture_scores["Low"] is not None:
        available["posture"] = (0.375, posture_scores)
    if facial_scores["Low"] is not None:
        available["facial"] = (0.375, facial_scores)
    if audio_levels and separate_audio is None:
        available["audio"] = (AUDIO_WEIGHT, audio_levels)
    weight_total = sum(item[0] for item in available.values())
    modality_weights = {name: weight / weight_total for name, (weight, _) in available.items()} if weight_total else {}
    final_scores = ({level: sum(modality_weights[name] * scores[level]
                               for name, (_, scores) in available.items())
                     for level in LEVELS} if available else {})
    score_total = sum(final_scores.values())
    if score_total > 0:
        final_scores = {key: value / score_total for key, value in final_scores.items()}
    canonical_level = max(final_scores, key=final_scores.get) if final_scores else None
    display_scores = {DISPLAY[key]: value for key, value in final_scores.items()}
    visual_names = [name for name in ("facial", "posture") if name in available]
    visual_weight_sum = sum(modality_weights[name] for name in visual_names)
    visual_scores = ({level: sum(modality_weights[name] * available[name][1][level]
                                 for name in visual_names) / visual_weight_sum
                      for level in ("Low", "Neutral", "Confident")}
                     if visual_names else {})
    method = "Experimental fixed-weight late fusion; only eligible aligned streams are included"
    score_type = "experimental weighted model score (not calibrated probability)"
    factor_groups = {
        "facial": ["Eye gaze direction and eye-contact proxy", "Head pitch, yaw and roll",
                   "Facial action features: smile, frown, jaw, brows and blink/squint"],
        "posture": posture_meta.get("features", []),
        "audio": ["Pitch variation", "Loudness", "Pauses", "Speech rate", "Filler rate"],
    }
    model_contributions = {
        name: {"weight": modality_weights[name],
               "scores": {"Low": float(scores["Low"]), "Medium": float(scores["Neutral"]),
                          "High": float(scores["Confident"])}}
        for name, (_, scores) in available.items()
    }
    audio_summary["weight"] = modality_weights.get("audio", 0.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in participant)
    prefix = out_dir / safe_id
    pd.DataFrame(rows).to_csv(prefix.with_name(prefix.name + "_windows.csv"), index=False)
    result = {
        "fusion_status": "experimental",
        "fusion_validated": False,
        "participant": participant, "video": str(video),
        "prediction": DISPLAY.get(canonical_level),
        "final_level": DISPLAY.get(canonical_level),
        "confidence_score": display_scores.get(DISPLAY.get(canonical_level)),
        "behavioral_metrics": behavioral_metrics,
        "audio_timeline": audio_rows if separate_audio is not None else [],
        "audio_aligned": separate_audio is None,
        "score_type": score_type,
        "prediction_scores": display_scores,
        "visual_prediction_scores": {"Low": visual_scores.get("Low"), "Medium": visual_scores.get("Neutral"), "High": visual_scores.get("Confident")},
        "model_contributions": model_contributions,
        "factor_groups": factor_groups,
        "feature_importance": {"facial": face_importance, "posture": posture_importance,
                               "audio": audio_summary.get("feature_importance", [])},
        "feature_importance_scope": "Global model-level feature importance: tree impurity importance or absolute linear coefficients, normalized to sum to 1. These rankings describe model reliance, not causal or per-video effects.",
        "audio": audio_summary,
        "windows_total": len(windows), "windows_scored": len(valid_rows),
        "facial_frames_detected": sum(finite(r.get("eye_contact_proxy")) is not None for r in face_frames),
        "facial_frames_sampled": face_sample_count,
        "fusion_method": method,
        "nominal_weights": {"facial": 0.375, "posture": 0.375, "audio": 0.25},
        "active_weights": modality_weights,
        "facial_model_classes": face_meta.get("class_names", {}),
        "posture_model": posture_meta.get("name", posture_model_dir.name),
        "posture_training_data": posture_meta.get("trained_on"),
        "note": ("No fusion classifier is trained or loaded. Facial, posture, and audio model scores "
                 "are combined by a fixed weighted late vote; unavailable streams have their weights "
                 "renormalized across available streams. Facial not-confident probability is split "
                 "equally between Low and Medium. Audio estimates map linearly from 1-3 to class scores; "
                 "audio and posture scores are exploratory and not calibrated confidence probabilities."),
        "window_output_csv": str(prefix.with_name(prefix.name + "_windows.csv")),
    }
    summary_path = prefix.with_name(prefix.name + "_prediction.json")
    summary_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result



def find_own_data_audio(video: Path, participant: str) -> Path | None:
    """Auto-pair Own Data videos with a participant folder's separate audio."""
    own_root = ROOT / "Own Data"
    try:
        video.resolve().relative_to(own_root.resolve())
    except ValueError:
        return None
    participant_dir = own_root / participant
    if not participant_dir.is_dir():
        return None
    supported = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma"}
    matches = [path for path in participant_dir.iterdir()
               if path.is_file() and path.suffix.lower() in supported
               and "audio" in path.stem.lower()]
    if len(matches) > 1:
        raise ValueError(f"More than one separate audio file found for {participant}; pass --audio explicitly.")
    return matches[0] if matches else None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Interview video to score")
    parser.add_argument("--participant-id", default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "modules/fusion/outputs/predictions")
    parser.add_argument("--face-model", type=Path, default=ROOT / "modules/facial/models/indian_facial_model_v0.1/facial_model.joblib")
    parser.add_argument("--face-meta", type=Path, default=ROOT / "modules/facial/models/indian_facial_model_v0.1/model_meta.json")
    parser.add_argument("--posture-model", type=Path, default=ROOT / "modules/posture/models/posture_v0.1")
    parser.add_argument("--face-weight", type=float, default=0.5,
                        help="Facial score weight; posture weight is 1 - this value")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for pose landmarks if available")
    parser.add_argument("--audio", type=Path, default=None,
                        help="Optional separate audio file; when supplied, video audio is ignored")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if not 0.0 <= args.face_weight <= 1.0:
        parser.error("--face-weight must be between 0 and 1")
    if not args.face_model.is_file() or not args.face_meta.is_file():
        parser.error("Facial model or its metadata is missing")
    participant = args.participant_id or args.video.stem.split("_")[0]
    separate_audio = args.audio.resolve() if args.audio else find_own_data_audio(args.video, participant)
    if separate_audio:
        print(f"Using separate audio file: {separate_audio}", flush=True)
    else:
        print("No separate audio file selected/found; audio will be extracted from the video track.", flush=True)
    predict_video(args.video.resolve(), participant,
                  args.output.resolve(), args.face_model.resolve(), args.face_meta.resolve(),
                  args.posture_model.resolve(), args.face_weight, args.gpu, separate_audio)


if __name__ == "__main__":
    main()