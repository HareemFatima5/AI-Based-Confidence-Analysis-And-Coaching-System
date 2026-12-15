"""Milestone 7 - audio inference.

predict_audio(path) never retrains anything and never raises for bad input:
it always returns a dictionary with status, prediction (or None), features and warnings.

Status values:
  "ok"             prediction produced by a model that passed its checks
  "development"    prediction produced, but the model did NOT pass its checks (not "usable"): not a reliable score
  "no_prediction"  features were extracted but NO prediction is returned (see `reason`)
  "error"          the input could not be used (see `errors`)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import config as cfg
from confidence_audio.features import ACOUSTIC_FEATURES, TRANSCRIPT_FEATURES, extract_acoustic_features, load_whisper, transcribe_array, transcript_features
from confidence_audio.preprocessing import SUPPORTED_EXTENSIONS, check_quality, to_mono_16k

_WHISPER_CACHE = {}   # the Whisper model is loaded once and reused


def _get_whisper():
    if "model" in _WHISPER_CACHE:
        return _WHISPER_CACHE["model"], _WHISPER_CACHE["status"]
    m, status = load_whisper()
    if m is not None:
        _WHISPER_CACHE.update(model=m, status=status)
    return m, status


STATUS_EXPLANATION = {
    "candidate_passed_cv_test_pending": "it passed cross-validation but has not been confirmed on the test split yet (run Milestone 6)",
    "failed_test_evaluation": "it did not beat the baselines on the held-out test split",
    "not_better_than_baseline": "it did not beat the simple baselines in cross-validation",
    "development_only_label_meaning_unconfirmed": "the meaning of the labels is not confirmed",
}

SCALE_NOTE = "estimated mean rater score: 1=low, 2=medium, 3=high perceived confidence; a regression estimate, not a probability"


def _result(status, **kw):
    base = {"status": status, "prediction": None, "prediction_raw": None, "prediction_scale": SCALE_NOTE,
            "reason": None, "features": {}, "warnings": [], "errors": [], "model": None, "uncertainty": None}
    base.update(kw)
    return base


def load_artifacts(model_dir=None):
    """Returns (model, config_dict, problem_message_or_None)."""
    mp = Path(model_dir) / cfg.MODEL_PATH.name if model_dir else cfg.MODEL_PATH
    cp = Path(model_dir) / cfg.MODEL_CONFIG_PATH.name if model_dir else cfg.MODEL_CONFIG_PATH
    if not mp.exists() or not cp.exists():
        return None, None, f"model artifacts not found ({mp.name}, {cp.name}). Run Milestone 5 first."
    try:
        return joblib.load(mp), json.loads(cp.read_text()), None
    except Exception as e:
        return None, None, f"model artifacts could not be loaded: {type(e).__name__}: {str(e)[:100]}"


def predict_audio(path, model_dir=None, allow_development_model=False, use_whisper=None):
    """
    path: audio file (.wav .flac .ogg .mp3).
    allow_development_model: if the saved model is development-only (label meaning unconfirmed or
        not better than the baselines), still return its number, clearly marked. Default: do NOT.
    use_whisper: None (default) = use Whisper automatically if the saved model needs transcript features
        (speech rate, fillers); True/False forces it on/off. Needs faster-whisper and the model download.
    """
    warnings, p = [], Path(str(path))

    # ---- 1. validate the input file
    if not p.exists() or not p.is_file():
        return _result("error", errors=[f"file not found: {p}"])
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return _result("error", errors=[f"unsupported file type '{p.suffix}'. Use one of {sorted(SUPPORTED_EXTENSIONS)}"])
    if p.stat().st_size == 0:
        return _result("error", errors=["file is empty (0 bytes)"])

    # ---- 2. same preprocessing as training: mono, 16 kHz
    try:
        y, orig_sr, n_ch = to_mono_16k(p)
    except Exception as e:
        return _result("error", errors=[f"audio could not be read (corrupted or unsupported): {type(e).__name__}: {str(e)[:100]}"])
    reason, qwarns = check_quality(y, cfg.TARGET_SR)
    if reason:
        return _result("error", errors=[f"recording rejected: {reason}"])
    warnings += qwarns
    if orig_sr != cfg.TARGET_SR or n_ch != 1:
        warnings.append(f"converted from {orig_sr} Hz / {n_ch} channel(s) to {cfg.TARGET_SR} Hz mono, like the training data")

    # ---- 3. model artifacts (we need to know which features the model uses)
    model, mc, problem = load_artifacts(model_dir)
    needs_transcript = bool(mc) and any(f in TRANSCRIPT_FEATURES for f in mc["features"])
    if use_whisper is None:
        use_whisper = needs_transcript

    # ---- 4. features (same functions as training)
    try:
        feats, fwarns = extract_acoustic_features(y, cfg.TARGET_SR)
    except Exception as e:
        return _result("error", errors=[f"feature extraction failed: {type(e).__name__}: {str(e)[:100]}"])
    warnings += fwarns
    whisper_note = None
    if use_whisper:
        wm, status = _get_whisper()
        if wm is None:
            whisper_note = f"Whisper unavailable: {status}"
        else:
            try:
                feats.update(transcript_features(transcribe_array(wm, y), feats["speech_span_s"]))
            except Exception as e:
                whisper_note = f"Whisper failed: {type(e).__name__}: {str(e)[:100]}"
        if whisper_note:
            warnings.append(whisper_note)
    clean = {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)) for k, v in feats.items()}
    if np.isnan(feats.get("f0_mean_hz", np.nan)):
        return _result("no_prediction", features=clean, warnings=warnings,
                       reason="no clear voiced speech was found (the recording looks like silence, noise or music), so no estimate is made")
    if model is None:
        return _result("no_prediction", reason=problem, features=clean, warnings=warnings)
    missing_t = [f for f in mc["features"] if f in TRANSCRIPT_FEATURES and pd.isna(feats.get(f, np.nan))]
    if missing_t:
        return _result("no_prediction", features=clean, warnings=warnings,
                       model={"name": mc["model_name"], "status": mc["validity"]["status"]},
                       reason=f"this model needs transcript features ({', '.join(missing_t)}) but they could not be computed "
                              f"({whisper_note or 'Whisper was switched off'}). Install faster-whisper (pip install faster-whisper) and try again.")

    # ---- 5. checks against what the model has seen
    drift = {k: (v, getattr(cfg, k, None)) for k, v in mc.get("audio_settings", {}).items()
             if k != "WHISPER_MODEL" and getattr(cfg, k, None) != v}
    if drift:
        return _result("no_prediction", features=clean, warnings=warnings, model={"name": mc["model_name"], "status": mc["validity"]["status"]},
                       reason="settings in config.py differ from the settings the model was trained with ("
                              + "; ".join(f"{k}: trained {a}, now {b}" for k, (a, b) in drift.items())
                              + "). Features would not be comparable. Restore config.py or re-run Milestones 2-6.")
    trained_sk = mc.get("versions", {}).get("scikit-learn")
    if trained_sk and trained_sk != sklearn.__version__:
        warnings.append(f"model was trained with scikit-learn {trained_sk} but {sklearn.__version__} is installed; results may differ slightly")
    lo, hi = mc["training_audio_duration_range_s"]
    dur = len(y) / cfg.TARGET_SR
    if dur < lo or dur > hi:
        warnings.append(f"clip length {dur:.1f}s is outside the training range ({lo:.1f}-{hi:.1f}s); rates and pauses may be unreliable")
    X = pd.DataFrame([feats]).reindex(columns=mc["features"])
    for f in mc["features"]:
        v = X[f].iloc[0]
        if pd.isna(v):
            warnings.append(f"feature '{f}' is missing; it was replaced by the training median")
        else:
            flo, fhi = mc["feature_ranges_train"][f]
            if v < flo or v > fhi:
                warnings.append(f"feature '{f}' = {v:.3g} is outside the training range [{flo:.3g}, {fhi:.3g}]")
    model_info = {"name": mc["model_name"], "status": mc["validity"]["status"], "created_utc": mc["created_utc"],
                  "label_meaning_confirmed": mc["validity"]["label_meaning_confirmed"]}

    # ---- 6. decide whether a prediction may be returned
    usable = mc["validity"]["status"] == "usable"
    if not usable and not allow_development_model:
        st = mc["validity"]["status"]
        why = (f"model status is '{st}': {STATUS_EXPLANATION.get(st, 'it did not pass its checks')}. A model is only used if it beats the mean "
               "baseline AND the recording-source baseline in cross-validation AND on the test split. "
               "No prediction is returned (set allow_development_model=True to see the number anyway, clearly marked).")
        return _result("no_prediction", reason=why, features=clean, warnings=warnings, model=model_info)

    raw = float(model.predict(X)[0])
    lo_t, hi_t = mc["target_range"]
    pred = float(np.clip(raw, lo_t, hi_t))
    unc = {"typical_abs_error_cv_MAE": mc["cv"]["best_cv_MAE"], "mean_baseline_cv_MAE": mc["cv"]["mean_baseline_cv_MAE"],
           "note": "Typical error of this model in grouped cross-validation (same 1-3 units). It is NOT a confidence interval."}
    if not usable:
        warnings.append("NOT A VALIDATED MODEL: it did not pass its checks. Do not treat this number as a reliable confidence score.")
    return _result("ok" if usable else "development", prediction=pred, prediction_raw=raw, features=clean,
                   warnings=warnings, model=model_info, uncertainty=unc)
