"""Milestone 3 - interpretable audio features.

Acoustic features (librosa + numpy) are always computed.
Transcript features (speech rate in words/min, filler words) need Whisper
(faster-whisper). If Whisper is not installed or its model cannot be downloaded,
those columns stay empty (NaN) and the reason is written to the report.
"""
import json
import re
from datetime import datetime, timezone

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import find_peaks

import config as cfg

# --------------------------------------------------------------------------
# Feature dictionary: what each column means (also saved to the report folder)
# --------------------------------------------------------------------------
FEATURE_DICTIONARY = [
    # name, group, unit, tool, definition, caveat
    ("duration_s", "length", "s", "numpy", "Length of the clip.", "Set by how the dataset was cut; not a behaviour."),
    ("speech_span_s", "length", "s", "librosa RMS", "Time from first to last speech frame (answer length proxy).", "Clips are excerpts, so this is not a full answer length."),
    ("active_speech_s", "length", "s", "librosa RMS", "Total time of speech frames.", "Depends on the speech threshold (SPEECH_TOP_DB)."),
    ("f0_mean_hz", "pitch", "Hz", "librosa pyin", "Mean fundamental frequency of voiced frames.", "Depends on the speaker's voice (sex, age), not only on confidence."),
    ("f0_std_hz", "pitch", "Hz", "librosa pyin", "Standard deviation of f0 (pitch variation).", "Also depends on the speaker's mean pitch."),
    ("f0_range_hz", "pitch", "Hz", "librosa pyin", "95th minus 5th percentile of f0 (pitch range).", "Sensitive to pitch-tracking errors (octave jumps)."),
    ("f0_std_semitones", "pitch", "semitones", "librosa pyin", "Std of f0 in semitones around the median (speaker-independent pitch variation).", "Preferred pitch-variation feature."),
    ("voiced_ratio", "voice", "0-1", "librosa pyin", "Voiced frames / all frames.", "Includes leading and trailing silence."),
    ("voiced_ratio_active", "voice", "0-1", "librosa pyin + RMS", "Voiced frames / speech frames.", "Depends on the speech threshold."),
    ("energy_mean_db", "energy", "dBFS", "librosa RMS", "Mean frame loudness over speech frames.", "Depends on microphone gain and distance: may reveal the recording source."),
    ("energy_std_db", "energy", "dB", "librosa RMS", "Std of frame loudness over speech frames (loudness variation).", "Natural speech dynamics; level-independent."),
    ("pause_count", "pause", "count", "librosa RMS", "Number of silent gaps >= MIN_PAUSE_S inside the speech span.", "Raw counts grow with clip length."),
    ("pause_total_s", "pause", "s", "librosa RMS", "Total time of those gaps.", "Grows with clip length."),
    ("pause_mean_s", "pause", "s", "librosa RMS", "Mean pause length (0 if no pause).", ""),
    ("pause_max_s", "pause", "s", "librosa RMS", "Longest pause (0 if no pause).", ""),
    ("pause_ratio", "pause", "0-1", "librosa RMS", "Pause time / speech span.", ""),
    ("pauses_per_min", "pause", "1/min", "librosa RMS", "Pauses per minute of speech span.", "Unstable for very short spans."),
    ("syllable_rate_proxy_per_s", "rate", "1/s", "scipy peaks on loudness curve", "Loudness peaks per second of speech (a rough syllable-rate PROXY).", "NOT validated against transcripts."),
    ("word_count", "transcript", "count", "Whisper", "Words in the transcript.", "Only if Whisper ran."),
    ("speech_rate_wpm", "transcript", "words/min", "Whisper", "Words per minute of speech span.", "Only if Whisper ran."),
    ("filler_count", "transcript", "count", "Whisper", "Count of um/uh/er/erm/hmm/mm tokens.", "Whisper often removes fillers: check against manual counts."),
    ("fillers_per_min", "transcript", "1/min", "Whisper", "Fillers per minute of speech span.", "Only if Whisper ran."),
]
FEATURE_NAMES = [d[0] for d in FEATURE_DICTIONARY]
ACOUSTIC_FEATURES = [n for n in FEATURE_NAMES if n not in ("word_count", "speech_rate_wpm", "filler_count", "fillers_per_min")]
TRANSCRIPT_FEATURES = ["word_count", "speech_rate_wpm", "filler_count", "fillers_per_min"]

# plausible ranges, used only to FLAG values (nothing is deleted)
PLAUSIBLE_RANGE = {
    "f0_mean_hz": (60, 450), "f0_std_hz": (0, 150), "f0_range_hz": (0, 400), "f0_std_semitones": (0, 8),
    "voiced_ratio": (0, 1), "voiced_ratio_active": (0, 1), "energy_mean_db": (-70, 0), "energy_std_db": (0, 30),
    "pause_ratio": (0, 1), "pauses_per_min": (0, 120), "syllable_rate_proxy_per_s": (0, 10),
    "duration_s": (0.5, 600), "speech_span_s": (0, 600), "active_speech_s": (0, 600),
    "speech_rate_wpm": (30, 300), "fillers_per_min": (0, 60),
}

FILLER_TOKEN = re.compile(r"^(u+m+|u+h+|e+r+m*|h+m+|m+h*m+)$")
FILLER_PROMPT = "Umm, uh, let me think, like, hmm... Okay, so, uh, here is what I think."


# --------------------------------------------------------------------------
# Acoustic features
# --------------------------------------------------------------------------
def _runs(mask: np.ndarray):
    """Start/length of every run of True in a boolean array."""
    padded = np.r_[False, mask, False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return edges[::2], edges[1::2] - edges[::2]


def extract_acoustic_features(y: np.ndarray, sr: int = None):
    """Returns (features_dict, warnings_list). All keys in ACOUSTIC_FEATURES are always present."""
    sr = sr or cfg.TARGET_SR
    warns = []
    f = {k: np.nan for k in ACOUSTIC_FEATURES}
    f["duration_s"] = len(y) / sr
    hop_s = cfg.HOP_LENGTH / sr

    # ---- loudness curve and speech frames
    rms = librosa.feature.rms(y=y, frame_length=cfg.FRAME_LENGTH, hop_length=cfg.HOP_LENGTH)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-8))
    active = db > (np.percentile(db, 95) - cfg.SPEECH_TOP_DB)
    idx = np.flatnonzero(active)
    if len(idx) < 5:
        warns.append("almost_no_speech_frames")
        return f, warns
    first, last = idx[0], idx[-1]
    f["speech_span_s"] = (last - first + 1) * hop_s
    f["active_speech_s"] = active.sum() * hop_s
    f["energy_mean_db"] = float(db[active].mean())
    f["energy_std_db"] = float(db[active].std())

    # ---- pauses (silent gaps inside the speech span only)
    gap = ~active[first:last + 1]
    starts, lens = _runs(gap)
    pause_s = lens * hop_s
    pause_s = pause_s[pause_s >= cfg.MIN_PAUSE_S]
    f["pause_count"] = int(len(pause_s))
    f["pause_total_s"] = float(pause_s.sum())
    f["pause_mean_s"] = float(pause_s.mean()) if len(pause_s) else 0.0
    f["pause_max_s"] = float(pause_s.max()) if len(pause_s) else 0.0
    f["pause_ratio"] = f["pause_total_s"] / f["speech_span_s"]
    f["pauses_per_min"] = f["pause_count"] / (f["speech_span_s"] / 60.0)
    if f["speech_span_s"] < 3:
        warns.append("speech_span_under_3s_rates_unstable")

    # ---- syllable-rate proxy: peaks of the smoothed loudness curve inside speech frames
    sm = np.convolve(db, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(sm, distance=12, prominence=3.0)
    peaks = peaks[active[peaks]]
    if f["active_speech_s"] >= 1.0:
        f["syllable_rate_proxy_per_s"] = len(peaks) / f["active_speech_s"]

    # ---- pitch (pyin)
    f0, voiced, _ = librosa.pyin(
        y, fmin=cfg.PITCH_FMIN_HZ, fmax=cfg.PITCH_FMAX_HZ, sr=sr,
        frame_length=cfg.PITCH_FRAME_LENGTH, hop_length=cfg.HOP_LENGTH,
    )
    voiced = voiced & np.isfinite(f0)
    f["voiced_ratio"] = float(voiced.mean())
    n = min(len(voiced), len(active))
    f["voiced_ratio_active"] = float((voiced[:n] & active[:n]).sum() / max(active[:n].sum(), 1))
    f0v = f0[voiced]
    if len(f0v) >= cfg.MIN_VOICED_FRAMES:
        f["f0_mean_hz"] = float(f0v.mean())
        f["f0_std_hz"] = float(f0v.std())
        f["f0_range_hz"] = float(np.percentile(f0v, 95) - np.percentile(f0v, 5))
        f["f0_std_semitones"] = float((12 * np.log2(f0v / np.median(f0v))).std())
    else:
        warns.append(f"few_voiced_frames_{len(f0v)}_pitch_features_missing")
    return f, warns


# --------------------------------------------------------------------------
# Whisper (optional)
# --------------------------------------------------------------------------
def count_fillers(text: str) -> int:
    tokens = re.findall(r"[a-z']+", text.lower())
    return sum(1 for t in tokens if FILLER_TOKEN.match(t))


def load_whisper(model_name: str = None, device: str = None, compute_type: str = None):
    """Returns (model or None, status_message)."""
    model_name = model_name or cfg.WHISPER_MODEL
    device = device or cfg.WHISPER_DEVICE
    compute_type = compute_type or cfg.WHISPER_COMPUTE_TYPE
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None, "faster-whisper not installed (pip install faster-whisper)"
    try:
        return WhisperModel(model_name, device=device, compute_type=compute_type), \
            f"loaded faster-whisper model '{model_name}' (device={device}, compute_type={compute_type})"
    except Exception as e:
        return None, f"could not load Whisper model '{model_name}': {type(e).__name__}: {str(e)[:120]}"


def transcribe_array(model, y: np.ndarray) -> str:
    segments, _ = model.transcribe(
        y.astype("float32"), language=cfg.WHISPER_LANGUAGE, initial_prompt=FILLER_PROMPT,
        beam_size=5, condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()


def transcript_features(text: str, speech_span_s: float) -> dict:
    words = re.findall(r"[A-Za-z']+", text)
    out = {"word_count": len(words), "filler_count": count_fillers(text)}
    if speech_span_s and speech_span_s >= 1.0:
        minutes = speech_span_s / 60.0
        out["speech_rate_wpm"] = len(words) / minutes
        out["fillers_per_min"] = out["filler_count"] / minutes
    else:
        out["speech_rate_wpm"] = np.nan
        out["fillers_per_min"] = np.nan
    return out


# --------------------------------------------------------------------------
# Whole-file helpers and pipeline
# --------------------------------------------------------------------------
def extract_file(path):
    """Load a processed 16 kHz mono WAV and extract acoustic features."""
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    feats, warns = extract_acoustic_features(y, sr)
    return feats, warns, y


def validate_features(df: pd.DataFrame) -> dict:
    report = {"n_rows": int(len(df)), "missing_by_feature": {}, "outside_plausible_range": {}, "non_finite": 0}
    for c in FEATURE_NAMES:
        if c in df:
            report["missing_by_feature"][c] = int(df[c].isna().sum())
    for c, (lo, hi) in PLAUSIBLE_RANGE.items():
        if c in df and df[c].notna().any():
            n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
            if n_out:
                report["outside_plausible_range"][c] = n_out
    num = df[[c for c in FEATURE_NAMES if c in df]].to_numpy(float)
    report["non_finite"] = int(np.isinf(num).sum())
    return report


def run(whisper: str = "auto", limit: int = None, verbose: bool = True) -> pd.DataFrame:
    """whisper: 'auto' (try, continue without), 'on' (fail if unavailable), 'off' (skip)."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    if not cfg.MANIFEST_CSV.exists():
        raise FileNotFoundError(f"{cfg.MANIFEST_CSV} not found. Run Milestone 2 (preprocessing) first.")
    cfg.FEATURE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(cfg.MANIFEST_CSV)
    todo = manifest[manifest.status == "ok"]
    if limit:
        todo = todo.head(limit)

    rows, transcripts = [], []
    whisper_model, whisper_status = None, "skipped (whisper='off')"
    if whisper != "off":
        whisper_model, whisper_status = load_whisper()
        if whisper_model is None and whisper == "on":
            raise RuntimeError(whisper_status)
    if verbose:
        print("Whisper:", whisper_status)
        print(f"Extracting features from {len(todo)} files ...")

    state = {"model": whisper_model, "status": whisper_status, "first_error": None, "tried_cpu": cfg.WHISPER_DEVICE == "cpu",
             "ok": 0, "failed": 0}

    def transcribe_safely(y):
        """Transcribe; if it fails on a non-CPU device, switch to CPU once and retry."""
        try:
            return transcribe_array(state["model"], y)
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:160]}"
            if state["first_error"] is None:
                state["first_error"] = msg
                if verbose:
                    print("Whisper transcription error (first one):", msg)
            if not state["tried_cpu"]:
                state["tried_cpu"] = True
                m, st = load_whisper(device="cpu", compute_type="int8")
                if m is not None:
                    state["model"] = m
                    state["status"] += f" | first attempt failed ({msg}); switched to CPU"
                    if verbose:
                        print("Switched Whisper to CPU and retrying.")
                    return transcribe_array(m, y)
            raise

    for i, r in enumerate(todo.itertuples(), 1):
        rec = {"audio_id": r.audio_id, "extraction_status": "ok", "feature_warnings": ""}
        fatal = None   # a Whisper error that must stop the run (only when whisper="on")
        try:
            feats, warns, y = extract_file(cfg.PROJECT_ROOT / r.processed_path)
            rec.update(feats)
            for t in TRANSCRIPT_FEATURES:
                rec[t] = np.nan
            if state["model"] is not None:
                try:
                    text = transcribe_safely(y)
                    rec.update(transcript_features(text, feats["speech_span_s"]))
                    transcripts.append({"audio_id": r.audio_id, "transcript": text})
                    state["ok"] += 1
                except Exception as e:
                    state["failed"] += 1
                    warns.append(f"whisper_failed:{type(e).__name__}: {str(e)[:100]}")
                    if whisper == "on":
                        fatal = RuntimeError(f"Whisper failed on {r.audio_id}: {type(e).__name__}: {e}")
            rec["feature_warnings"] = ";".join(warns)
        except Exception as e:
            rec.update(extraction_status=f"failed: {str(e)[:100]}")
            for k in FEATURE_NAMES:
                rec.setdefault(k, np.nan)
        if fatal is not None:
            raise fatal
        rows.append(rec)
        if verbose and i % 50 == 0:
            print(f"  {i}/{len(todo)}")

    whisper_status = state["status"]
    if whisper_model is not None and state["ok"] == 0:
        whisper_status += f" | WARNING: transcription failed for ALL files. First error: {state['first_error']}"
        if verbose:
            print("WARNING:", whisper_status)
    feats = pd.DataFrame(rows)[["audio_id", "extraction_status", "feature_warnings"] + FEATURE_NAMES]
    feats.to_csv(cfg.FEATURES_CSV, index=False)
    pd.DataFrame(FEATURE_DICTIONARY, columns=["feature", "group", "unit", "tool", "definition", "caveat"]).to_csv(
        cfg.FEATURE_REPORT_DIR / "feature_dictionary.csv", index=False)
    if transcripts:
        pd.DataFrame(transcripts).to_csv(cfg.FEATURE_REPORT_DIR / "transcripts.csv", index=False)

    # consistency check: duration from features vs duration in the manifest
    chk = feats.merge(manifest[["audio_id", "processed_duration_s"]], on="audio_id")
    dur_err = float((chk.duration_s - chk.processed_duration_s).abs().max())

    val = validate_features(feats)
    val.update({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "whisper_status": whisper_status,
        "whisper_files_transcribed": state["ok"],
        "whisper_files_failed": state["failed"],
        "whisper_first_error": state["first_error"],
        "transcript_features_available": bool(feats[TRANSCRIPT_FEATURES].notna().any().any()),
        "extraction_failures": int((feats.extraction_status != "ok").sum()),
        "files_with_warnings": int((feats.feature_warnings != "").sum()),
        "max_duration_difference_vs_manifest_s": dur_err,
        "settings": {k: getattr(cfg, k) for k in ("FRAME_LENGTH", "HOP_LENGTH", "PITCH_FMIN_HZ", "PITCH_FMAX_HZ",
                                                  "PITCH_FRAME_LENGTH", "MIN_VOICED_FRAMES", "SPEECH_TOP_DB",
                                                  "MIN_PAUSE_S", "WHISPER_MODEL")},
        "summary_stats": feats[ACOUSTIC_FEATURES].describe().round(3).to_dict(),
    })
    (cfg.FEATURE_REPORT_DIR / "feature_validation.json").write_text(json.dumps(val, indent=2, default=str))

    cols = [c for c in ACOUSTIC_FEATURES if feats[c].notna().any()]
    ncol = 4
    fig, ax = plt.subplots(int(np.ceil(len(cols) / ncol)), ncol, figsize=(16, 3 * np.ceil(len(cols) / ncol)))
    for a, c in zip(ax.ravel(), cols):
        feats[c].dropna().plot.hist(bins=25, ax=a, title=c)
        a.set_ylabel("")
    for a in ax.ravel()[len(cols):]:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(cfg.FEATURE_REPORT_DIR / "feature_histograms.png", dpi=110)
    plt.close()

    md = ["# Feature extraction report (auto-generated)\n",
          f"- Files processed: **{len(feats)}**, extraction failures: **{val['extraction_failures']}**, files with warnings: **{val['files_with_warnings']}**",
          f"- Whisper: {whisper_status}",
          f"- Whisper files transcribed: {state['ok']}, failed: {state['failed']}",
          f"- Transcript features available: **{val['transcript_features_available']}** (speech rate in words/min and fillers need Whisper)",
          f"- Values outside plausible ranges (flagged, not removed): {val['outside_plausible_range']}",
          f"- Non-finite values: {val['non_finite']}; max duration difference vs manifest: {dur_err:.6f} s",
          "- Feature definitions: `feature_dictionary.csv`"]
    (cfg.FEATURE_REPORT_DIR / "report.md").write_text("\n".join(md))
    if verbose:
        print(json.dumps({k: val[k] for k in ("extraction_failures", "files_with_warnings", "outside_plausible_range",
                                              "transcript_features_available", "non_finite")}, indent=2))
    return feats
