"""Milestone 2 - audio preprocessing.

Reads every raw WAV (never modifies it), converts it to mono 16 kHz, saves it
under data/processed/audio_16k_mono/, records every failure, and writes a manifest
that links each processed file to its original file and its labels.
"""
import json
import os
from datetime import datetime, timezone
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

import config as cfg
from confidence_audio.utils import SPEAKER_GROUP_STATUS, guess_speaker_group, mean_valid_rating, probable_corpus_of, source_style_of, valid_ratings  # noqa: E501

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}


def load_audio_mono(path):
    """Read a file and average the channels. Returns (samples, sample_rate, n_channels)."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr), int(x.shape[1])


def resample_to_target(y: np.ndarray, sr: int, target_sr: int = None) -> np.ndarray:
    target_sr = target_sr or cfg.TARGET_SR
    if sr == target_sr:
        return y.astype("float32")
    g = gcd(int(sr), int(target_sr))
    return resample_poly(y, target_sr // g, sr // g).astype("float32")


def to_mono_16k(path):
    """Shared by training-time preprocessing and inference. Returns (samples, original_sr, original_channels)."""
    y, sr, n_ch = load_audio_mono(path)
    return resample_to_target(y, sr), sr, n_ch


def rms_dbfs(y: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(y**2))) if len(y) else 0.0
    return 20 * np.log10(rms) if rms > 0 else -120.0


def check_quality(y: np.ndarray, sr: int):
    """Returns (failure_reason or '', list_of_warnings). Used for training files and inference."""
    warns = []
    if len(y) == 0:
        return "empty_audio", warns
    if not np.all(np.isfinite(y)):
        return "non_finite_samples", warns
    dur = len(y) / sr
    if dur < cfg.MIN_DURATION_S:
        return f"too_short_{dur:.2f}s", warns
    level = rms_dbfs(y)
    if level < cfg.SILENT_RMS_DBFS:
        return f"silent_rms_{level:.1f}dBFS", warns
    if level < cfg.QUIET_RMS_DBFS:
        warns.append(f"very_quiet_{level:.1f}dBFS")
    if np.mean(np.abs(y) >= 0.999) > 0.001:
        warns.append("clipping_over_0.1pct")
    return "", warns


def rel(path: Path) -> str:
    """Path relative to the project folder, with forward slashes (works on Windows and Colab)."""
    return Path(os.path.relpath(str(path), str(cfg.PROJECT_ROOT))).as_posix()


def build_label_table() -> pd.DataFrame:
    mapping = pd.read_csv(cfg.MAPPING_CSV)
    labels = pd.read_csv(cfg.LABELS_CSV)
    t = mapping.merge(labels, on="audio_id", how="left")
    # 0 = "not sure" is MISSING, not the lowest confidence. The original columns user1..user3 are kept unchanged.
    v = valid_ratings(t, cfg.RATER_COLUMNS, cfg.UNSURE_VALUE)
    t["n_valid_ratings"] = v.notna().sum(axis=1)
    t["n_unsure"] = (t[cfg.RATER_COLUMNS] == cfg.UNSURE_VALUE).sum(axis=1)
    t["rating_mean"] = mean_valid_rating(t, cfg.RATER_COLUMNS, cfg.MIN_VALID_RATINGS, cfg.UNSURE_VALUE)
    return t


def run(verbose: bool = True) -> pd.DataFrame:
    for p in (cfg.RAW_DIR, cfg.MAPPING_CSV, cfg.LABELS_CSV):
        if not Path(p).exists():
            raise FileNotFoundError(f"Not found: {p}. Unzip the dataset into data/raw/audioFiles_with_ids/")
    cfg.PROCESSED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    cfg.PREPROCESS_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    table = build_label_table()
    rows = []
    for i, r in enumerate(table.itertuples(index=False), 1):
        raw_path = cfg.RAW_DIR / r.filename
        group = guess_speaker_group(r.filename)
        rec = {
            "audio_id": r.audio_id,
            "original_filename": r.filename,
            "original_path": rel(raw_path),
            "processed_path": "",
            "status": "",
            "failure_reason": "",
            "warnings": "",
            "original_sr": np.nan,
            "original_channels": np.nan,
            "original_duration_s": np.nan,
            "processed_sr": np.nan,
            "processed_duration_s": np.nan,
            "processed_rms_dbfs": np.nan,
            "speaker_group_guess": group,
            "speaker_group_status": SPEAKER_GROUP_STATUS,
            "source_style": source_style_of(r.filename, group),
        }
        for c in cfg.RATER_COLUMNS + ["rating_mean", "n_valid_ratings", "n_unsure"]:
            rec[c] = getattr(r, c)
        rec["label_status"] = "ok" if not pd.isna(r.rating_mean) else f"fewer_than_{cfg.MIN_VALID_RATINGS}_valid_ratings"
        rec["probable_corpus"] = probable_corpus_of(rec["source_style"])

        if not raw_path.exists():
            rec.update(status="failed", failure_reason="missing_audio_file")
            rows.append(rec)
            continue
        try:
            y, sr, n_ch = to_mono_16k(raw_path)
            rec.update(original_sr=sr, original_channels=n_ch)
            info = sf.info(str(raw_path))
            rec["original_duration_s"] = info.frames / info.samplerate
            reason, warns = check_quality(y, cfg.TARGET_SR)
            rec["warnings"] = ";".join(warns)
            if reason:
                rec.update(status="failed", failure_reason=reason)
            else:
                out = cfg.PROCESSED_AUDIO_DIR / f"{r.audio_id}.wav"
                sf.write(str(out), np.clip(y, -1.0, 1.0), cfg.TARGET_SR, subtype="PCM_16")
                rec.update(
                    status="ok",
                    processed_path=rel(out),
                    processed_sr=cfg.TARGET_SR,
                    processed_duration_s=len(y) / cfg.TARGET_SR,
                    processed_rms_dbfs=rms_dbfs(y),
                )
        except Exception as e:  # corrupted or unsupported file
            rec.update(status="failed", failure_reason=f"read_or_convert_error: {str(e)[:100]}")
        rows.append(rec)
        if verbose and i % 100 == 0:
            print(f"  processed {i}/{len(table)}")

    manifest = pd.DataFrame(rows)

    # verify: read every processed file back and confirm mono / 16 kHz
    bad_verify = []
    for r in manifest[manifest.status == "ok"].itertuples():
        info = sf.info(str(cfg.PROJECT_ROOT / r.processed_path))
        if info.samplerate != cfg.TARGET_SR or info.channels != 1:
            bad_verify.append(r.audio_id)
    manifest.to_csv(cfg.MANIFEST_CSV, index=False)
    failures = manifest[manifest.status != "ok"][["audio_id", "original_filename", "failure_reason"]]
    failures.to_csv(cfg.PREPROCESS_REPORT_DIR / "failures.csv", index=False)

    ok = manifest[manifest.status == "ok"]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_in_manifest": int(len(manifest)),
        "processed_ok": int(len(ok)),
        "failed": int(len(failures)),
        "failure_reasons": failures.failure_reason.value_counts().to_dict(),
        "label_status_counts_all_rows": manifest.label_status.value_counts().to_dict(),
        "label_status_counts_processed_ok": ok.label_status.value_counts().to_dict(),
        "clips_with_any_unsure_rating_processed_ok": int((ok.n_unsure > 0).sum()),
        "clips_with_warnings": int((ok.warnings != "").sum()),
        "warning_counts": pd.Series(";".join(ok.warnings[ok.warnings != ""]).split(";")).value_counts().to_dict()
        if (ok.warnings != "").any() else {},
        "original_sample_rates_ok": {str(k): int(v) for k, v in ok.original_sr.value_counts().items()},
        "original_channels_ok": {str(k): int(v) for k, v in ok.original_channels.value_counts().items()},
        "processed_sr": cfg.TARGET_SR,
        "processed_verification_errors": bad_verify,
        "processed_duration_s": ok.processed_duration_s.describe().round(2).to_dict(),
        "max_abs_duration_change_s": float((ok.processed_duration_s - ok.original_duration_s).abs().max()),
        "amplitude_normalisation": "none (loudness is kept; features use relative measures)",
        "speaker_group_note": "speaker_group_guess comes from filenames and is UNVERIFIED",
    }
    (cfg.PREPROCESS_REPORT_DIR / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    md = ["# Preprocessing report (auto-generated)\n",
          f"- Manifest rows: **{summary['rows_in_manifest']}**, processed OK: **{summary['processed_ok']}**, failed: **{summary['failed']}**",
          f"- Failure reasons: {summary['failure_reasons']}",
          f"- Processed format: mono, {cfg.TARGET_SR} Hz, 16-bit WAV; verification errors: {len(bad_verify)}",
          f"- Original sample rates (processed files): {summary['original_sample_rates_ok']}",
          f"- Label status of processed clips: {summary['label_status_counts_processed_ok']} ('not sure' = 0 is treated as missing)",
          "- Raw audio was not modified. No loudness normalisation was applied.",
          "- `speaker_group_guess` is a filename guess and is UNVERIFIED."]
    (cfg.PREPROCESS_REPORT_DIR / "report.md").write_text("\n".join(md))
    if verbose:
        print(json.dumps({k: summary[k] for k in ("rows_in_manifest", "processed_ok", "failed", "failure_reasons",
                                                   "processed_verification_errors", "max_abs_duration_change_s")}, indent=2))
    return manifest
