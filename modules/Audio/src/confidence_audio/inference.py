"""
Milestone 7 - Audio Confidence Inference.

ConfiCoach: AI-Based Confidence Analysis and Coaching System.

This module:
- Loads the existing trained audio model.
- Uses the same preprocessing and features as training.
- Detects out-of-training-range features.
- Preserves actual measured feature values.
- Distinguishes experimental and usable predictions.
- Does not retrain or modify the saved model.

Status values:
    ok             : Model passed its saved validation checks.
    development    : Experimental prediction only.
    no_prediction  : Features available, but prediction withheld.
    error          : Input or processing error.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import config as cfg

from confidence_audio.features import (
    ACOUSTIC_FEATURES,
    TRANSCRIPT_FEATURES,
    extract_acoustic_features,
    load_whisper,
    transcribe_array,
    transcript_features,
)

from confidence_audio.preprocessing import (
    SUPPORTED_EXTENSIONS,
    check_quality,
    to_mono_16k,
)


# ============================================================
# 1. WHISPER CACHE
# ============================================================

_WHISPER_CACHE = {}


def _get_whisper():
    """Load Whisper once and reuse it."""

    if "model" in _WHISPER_CACHE:
        return (
            _WHISPER_CACHE["model"],
            _WHISPER_CACHE["status"],
        )

    model, status = load_whisper()

    if model is not None:
        _WHISPER_CACHE.update(
            model=model,
            status=status,
        )

    return model, status


# ============================================================
# 2. MODEL STATUS EXPLANATIONS
# ============================================================

STATUS_EXPLANATION = {
    "candidate_passed_cv_test_pending": (
        "The model passed cross-validation but has not "
        "been confirmed on the held-out test split."
    ),

    "failed_test_evaluation": (
        "The model did not outperform the required "
        "baselines on the held-out test split."
    ),

    "not_better_than_baseline": (
        "The model did not outperform the simple "
        "baselines during cross-validation."
    ),

    "development_only_label_meaning_unconfirmed": (
        "The meaning of the confidence labels "
        "has not been confirmed."
    ),
}


SCALE_NOTE = (
    "Estimated mean rater score: "
    "1=Low, 2=Medium, 3=High perceived confidence. "
    "This is a regression estimate, not a probability."
)


# ============================================================
# 3. STANDARD RESULT STRUCTURE
# ============================================================

def _result(status, **kwargs):
    """Return a consistent result dictionary."""

    base = {
        "status": status,
        "prediction": None,
        "prediction_raw": None,
        "prediction_scale": SCALE_NOTE,

        "reason": None,

        "features": {},
        "warnings": [],
        "errors": [],

        "model": None,
        "uncertainty": None,

        # Additional integration fields
        "model_validated": False,
        "experimental": False,
        "eligible_for_validated_fusion": False,

        # Additional diagnostic fields
        "out_of_range_features": [],
        "missing_features": [],
        "warning_summary": {},
        "audio_duration_s": None,
    }

    base.update(kwargs)

    # Remove exact duplicate warnings.
    base["warnings"] = list(
        dict.fromkeys(base["warnings"])
    )

    base["warning_summary"] = {
        "total_warnings": len(base["warnings"]),
        "out_of_range_count": len(
            base["out_of_range_features"]
        ),
        "missing_feature_count": len(
            base["missing_features"]
        ),
        "experimental_prediction": base["experimental"],
    }

    return base


# ============================================================
# 4. CLEAN FEATURE VALUES
# ============================================================

def _clean_features(features):
    """
    Convert feature values into JSON-compatible numbers.

    Missing or non-finite values are returned as None.
    Actual finite measurements are not modified.
    """

    clean = {}

    for name, value in features.items():

        try:
            if value is None:
                clean[name] = None
                continue

            numeric_value = float(value)

            if not np.isfinite(numeric_value):
                clean[name] = None
            else:
                clean[name] = numeric_value

        except (TypeError, ValueError, OverflowError):
            clean[name] = None

    return clean


# ============================================================
# 5. LOAD EXISTING MODEL ARTIFACTS
# ============================================================

def load_artifacts(model_dir=None):
    """
    Load the trained model and its configuration.

    Returns:
        model, configuration, error_message
    """

    if model_dir:
        model_path = (
            Path(model_dir) / cfg.MODEL_PATH.name
        )

        config_path = (
            Path(model_dir) / cfg.MODEL_CONFIG_PATH.name
        )

    else:
        model_path = cfg.MODEL_PATH
        config_path = cfg.MODEL_CONFIG_PATH

    if not model_path.exists():
        return (
            None,
            None,
            f"Model file not found: {model_path}",
        )

    if not config_path.exists():
        return (
            None,
            None,
            f"Model configuration not found: {config_path}",
        )

    try:
        model_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        required_keys = [
            "features",
            "model_name",
            "validity",
            "feature_ranges_train",
            "training_audio_duration_range_s",
            "target_range",
        ]

        missing_keys = [
            key
            for key in required_keys
            if key not in model_config
        ]

        if missing_keys:
            return (
                None,
                None,
                "Model configuration is incomplete: "
                + ", ".join(missing_keys),
            )

        model = joblib.load(model_path)

        return model, model_config, None

    except Exception as exc:
        return (
            None,
            None,
            "Model artifacts could not be loaded: "
            f"{type(exc).__name__}: {str(exc)[:150]}",
        )


# ============================================================
# 6. MODEL INFORMATION
# ============================================================

def _model_information(model_config):
    """Extract model metadata safely."""

    if not model_config:
        return None

    validity = model_config.get("validity", {})

    status = validity.get("status", "unknown")

    return {
        "name": model_config.get("model_name"),
        "status": status,
        "created_utc": model_config.get("created_utc"),

        "label_meaning_confirmed": validity.get(
            "label_meaning_confirmed",
            False,
        ),

        "validated": status == "usable",

        "status_explanation": STATUS_EXPLANATION.get(
            status,
            (
                "The model passed its saved validation checks."
                if status == "usable"
                else "The model has not passed validation."
            ),
        ),
    }


# ============================================================
# 7. TRAINING RANGE CHECK
# ============================================================

def _check_feature_ranges(features, model_config):
    """
    Compare measured features with observed training ranges.

    Important:
    - Do not modify training ranges.
    - Do not clip measured features.
    - Do not replace out-of-range measurements.
    """

    warnings = []
    out_of_range = []
    missing_features = []

    ranges = model_config.get(
        "feature_ranges_train",
        {},
    )

    for feature_name in model_config["features"]:

        value = features.get(feature_name)

        # Check missing feature.
        if value is None:

            missing_features.append(feature_name)

            warnings.append(
                f"Required feature '{feature_name}' "
                "could not be measured."
            )

            continue

        # Skip if training range is unavailable.
        if feature_name not in ranges:
            continue

        lower, upper = ranges[feature_name]

        if value < lower:
            direction = "below"
            difference = lower - value

        elif value > upper:
            direction = "above"
            difference = value - upper

        else:
            continue

        training_span = upper - lower

        relative_difference = (
            difference / training_span
            if training_span > 0
            else None
        )

        out_of_range.append({
            "feature": feature_name,
            "value": float(value),
            "training_min": float(lower),
            "training_max": float(upper),
            "direction": direction,
            "difference": float(difference),
            "difference_relative_to_training_span": (
                float(relative_difference)
                if relative_difference is not None
                else None
            ),
            "value_retained": True,
        })

        warnings.append(
            f"Outside training range: "
            f"{feature_name} = {value:.3g}; "
            f"observed training range "
            f"[{lower:.3g}, {upper:.3g}]. "
            "Actual measured value retained."
        )

    return warnings, out_of_range, missing_features


# ============================================================
# 8. MAIN AUDIO PREDICTION FUNCTION
# ============================================================

def predict_audio(
    path,
    model_dir=None,
    allow_development_model=False,
    use_whisper=None,
):
    """
    Extract audio features and optionally predict confidence.

    Parameters
    ----------
    path:
        Path to an audio recording.

    model_dir:
        Optional directory containing the trained model
        and its configuration.

    allow_development_model:
        False: Do not return an unvalidated prediction.
        True: Return an explicitly experimental prediction.

    use_whisper:
        None: Automatically determine whether Whisper is needed.
        True: Enable Whisper.
        False: Disable Whisper.

    Returns
    -------
    dict:
        Features, prediction, model status, warnings,
        validation information and diagnostic details.
    """

    warnings = []

    # --------------------------------------------------------
    # STEP 1: Validate input file
    # --------------------------------------------------------

    try:
        audio_path = Path(str(path))

        if not audio_path.exists():
            return _result(
                "error",
                errors=[
                    f"Audio file not found: {audio_path}"
                ],
            )

        if not audio_path.is_file():
            return _result(
                "error",
                errors=["The supplied path is not a file."],
            )

        if (
            audio_path.suffix.lower()
            not in SUPPORTED_EXTENSIONS
        ):
            return _result(
                "error",
                errors=[
                    f"Unsupported audio format: "
                    f"{audio_path.suffix}. "
                    f"Supported formats: "
                    f"{sorted(SUPPORTED_EXTENSIONS)}"
                ],
            )

        if audio_path.stat().st_size == 0:
            return _result(
                "error",
                errors=["The audio file is empty."],
            )

    except Exception as exc:
        return _result(
            "error",
            errors=[
                f"Invalid audio input: {str(exc)[:150]}"
            ],
        )

    # --------------------------------------------------------
    # STEP 2: Preprocess audio
    # --------------------------------------------------------

    try:
        y, original_sr, channels = to_mono_16k(
            audio_path
        )

        quality_reason, quality_warnings = check_quality(
            y,
            cfg.TARGET_SR,
        )

        warnings.extend(quality_warnings)

        if quality_reason:
            return _result(
                "error",
                warnings=warnings,
                errors=[
                    f"Recording rejected: {quality_reason}"
                ],
            )

    except Exception as exc:
        return _result(
            "error",
            errors=[
                "Audio could not be processed: "
                f"{type(exc).__name__}: {str(exc)[:150]}"
            ],
        )

    duration = len(y) / cfg.TARGET_SR

    if original_sr != cfg.TARGET_SR or channels != 1:
        warnings.append(
            f"Audio converted from {original_sr} Hz "
            f"and {channels} channel(s) to "
            f"{cfg.TARGET_SR} Hz mono."
        )

    # --------------------------------------------------------
    # STEP 3: Load existing trained model
    # --------------------------------------------------------

    model, mc, model_problem = load_artifacts(
        model_dir
    )

    model_info = _model_information(mc)

    model_status = (
        model_info["status"]
        if model_info
        else "unavailable"
    )

    model_validated = model_status == "usable"

    needs_transcript = bool(mc) and any(
        feature in TRANSCRIPT_FEATURES
        for feature in mc["features"]
    )

    if use_whisper is None:
        use_whisper = needs_transcript

    # --------------------------------------------------------
    # STEP 4: Extract acoustic features
    # --------------------------------------------------------

    try:
        features, feature_warnings = (
            extract_acoustic_features(
                y,
                cfg.TARGET_SR,
            )
        )

        warnings.extend(feature_warnings)

    except Exception as exc:
        return _result(
            "error",
            model=model_info,
            model_validated=model_validated,
            audio_duration_s=duration,
            warnings=warnings,
            errors=[
                "Acoustic feature extraction failed: "
                f"{type(exc).__name__}: {str(exc)[:150]}"
            ],
        )

    # --------------------------------------------------------
    # STEP 5: Extract Whisper transcript features
    # --------------------------------------------------------

    whisper_note = None

    if use_whisper:

        try:
            whisper_model, whisper_status = (
                _get_whisper()
            )

            if whisper_model is None:

                whisper_note = (
                    f"Whisper unavailable: "
                    f"{whisper_status}"
                )

            else:

                transcript = transcribe_array(
                    whisper_model,
                    y,
                )

                text_features = transcript_features(
                    transcript,
                    features["speech_span_s"],
                )

                features.update(text_features)

        except Exception as exc:

            whisper_note = (
                "Whisper transcription failed: "
                f"{type(exc).__name__}: {str(exc)[:150]}"
            )

        if whisper_note:
            warnings.append(whisper_note)

    # Preserve missing features as None.
    for feature_name in (
        list(ACOUSTIC_FEATURES)
        + list(TRANSCRIPT_FEATURES)
    ):
        features.setdefault(feature_name, None)

    clean = _clean_features(features)

    # Common fields for every subsequent result.
    common = {
        "features": clean,
        "warnings": warnings,
        "model": model_info,
        "model_validated": model_validated,
        "audio_duration_s": float(duration),
    }

    # --------------------------------------------------------
    # STEP 6: Check voiced speech
    # --------------------------------------------------------

    if clean.get("f0_mean_hz") is None:

        return _result(
            "no_prediction",
            **common,
            reason=(
                "No clear voiced speech was detected. "
                "The recording may contain silence, "
                "noise or insufficient speech."
            ),
        )

    # --------------------------------------------------------
    # STEP 7: Check model availability
    # --------------------------------------------------------

    if model is None or mc is None:

        return _result(
            "no_prediction",
            **common,
            reason=(
                model_problem
                or "Trained model unavailable."
            ),
        )

    # --------------------------------------------------------
    # STEP 8: Check preprocessing compatibility
    # --------------------------------------------------------

    settings_drift = {}

    for setting, trained_value in mc.get(
        "audio_settings",
        {},
    ).items():

        # Whisper compatibility matters when used.
        if (
            setting == "WHISPER_MODEL"
            and not use_whisper
        ):
            continue

        current_value = getattr(
            cfg,
            setting,
            None,
        )

        if current_value != trained_value:

            settings_drift[setting] = (
                trained_value,
                current_value,
            )

    if settings_drift:

        differences = "; ".join(
            f"{name}: trained={old}, current={new}"
            for name, (old, new)
            in settings_drift.items()
        )

        return _result(
            "no_prediction",
            **common,
            reason=(
                "Current audio settings differ from "
                "the original training settings. "
                f"{differences}. "
                "Restore the original settings "
                "before prediction."
            ),
        )

    # --------------------------------------------------------
    # STEP 9: Check library compatibility
    # --------------------------------------------------------

    trained_sklearn = mc.get(
        "versions",
        {},
    ).get("scikit-learn")

    if (
        trained_sklearn
        and trained_sklearn != sklearn.__version__
    ):

        warnings.append(
            f"Model was trained using scikit-learn "
            f"{trained_sklearn}, but "
            f"{sklearn.__version__} is installed. "
            "Compatibility is not guaranteed."
        )

    # --------------------------------------------------------
    # STEP 10: Check recording duration
    # --------------------------------------------------------

    lower_duration, upper_duration = mc[
        "training_audio_duration_range_s"
    ]

    if (
        duration < lower_duration
        or duration > upper_duration
    ):

        warnings.append(
            f"Recording duration {duration:.2f}s "
            f"is outside the observed training "
            f"duration range "
            f"[{lower_duration:.2f}, "
            f"{upper_duration:.2f}]s. "
            "Prediction reliability is uncertain."
        )

    # --------------------------------------------------------
    # STEP 11: Check training feature ranges
    # --------------------------------------------------------

    try:

        (
            range_warnings,
            out_of_range,
            missing_features,
        ) = _check_feature_ranges(clean, mc)

        warnings.extend(range_warnings)

    except Exception as exc:

        return _result(
            "no_prediction",
            **common,
            reason=(
                "Feature range checks could not "
                f"be completed: {str(exc)[:150]}"
            ),
        )

    common.update({
        "out_of_range_features": out_of_range,
        "missing_features": missing_features,
    })

    # --------------------------------------------------------
    # STEP 12: Check required missing features
    # --------------------------------------------------------

    if missing_features:

        return _result(
            "no_prediction",
            **common,
            reason=(
                "Required features are unavailable: "
                + ", ".join(missing_features)
                + ". No confidence prediction is returned."
            ),
        )

    # --------------------------------------------------------
    # STEP 13: Check model validation status
    # --------------------------------------------------------

    if not model_validated:

        explanation = STATUS_EXPLANATION.get(
            model_status,
            "The model has not passed validation.",
        )

        warnings.append(
            f"Experimental audio model "
            f"({model_status}): {explanation} "
            "Not a reliable confidence score."
        )

        if not allow_development_model:

            return _result(
                "no_prediction",
                **common,
                reason=(
                    "Audio features were successfully "
                    "extracted, but the model has not "
                    "passed validation. "
                    "Prediction withheld."
                ),
            )

    # --------------------------------------------------------
    # STEP 14: Prepare model input
    # --------------------------------------------------------

    X = pd.DataFrame(
        [clean]
    ).reindex(
        columns=mc["features"]
    )

    # --------------------------------------------------------
    # STEP 15: Generate prediction
    # --------------------------------------------------------

    try:

        raw_prediction = float(
            model.predict(X)[0]
        )

        if not np.isfinite(raw_prediction):

            return _result(
                "no_prediction",
                **common,
                reason=(
                    "The model returned a non-finite "
                    "prediction."
                ),
            )

        target_min, target_max = mc[
            "target_range"
        ]

        prediction = float(
            np.clip(
                raw_prediction,
                target_min,
                target_max,
            )
        )

        if prediction != raw_prediction:

            warnings.append(
                "Regression output was bounded "
                "to the configured target scale. "
                "The raw prediction is also retained."
            )

    except Exception as exc:

        return _result(
            "no_prediction",
            **common,
            reason=(
                "Model prediction failed: "
                f"{type(exc).__name__}: "
                f"{str(exc)[:150]}"
            ),
        )

    # --------------------------------------------------------
    # STEP 16: Report model uncertainty
    # --------------------------------------------------------

    cv_results = mc.get("cv", {})

    uncertainty = {
        "typical_abs_error_cv_MAE": (
            cv_results.get("best_cv_MAE")
        ),

        "mean_baseline_cv_MAE": (
            cv_results.get("mean_baseline_cv_MAE")
        ),

        "note": (
            "Typical absolute error observed during "
            "grouped cross-validation. "
            "This is not a confidence interval."
        ),
    }

    # --------------------------------------------------------
    # STEP 17: Final prediction status
    # --------------------------------------------------------

    experimental = not model_validated

    final_status = (
        "development"
        if experimental
        else "ok"
    )

    # Conservative integration gate:
    # Out-of-range inputs require additional review.
    eligible_for_fusion = (
        model_validated
        and not out_of_range
        and not missing_features
        and lower_duration <= duration <= upper_duration
        and (
            not trained_sklearn
            or trained_sklearn == sklearn.__version__
        )
    )

    if model_validated and not eligible_for_fusion:

        warnings.append(
            "Prediction is available, but input or "
            "environment compatibility warnings require "
            "review before validated fusion."
        )

    return _result(
        final_status,
        **common,

        prediction=prediction,
        prediction_raw=raw_prediction,

        experimental=experimental,

        eligible_for_validated_fusion=(
            eligible_for_fusion
        ),

        uncertainty=uncertainty,
    )
