"""
Milestone 1: Dataset inspection and validation (audio module).

What it does (read-only: it never changes your raw data):
  1. Checks that the two CSV files and the WAV files match each other.
  2. Reads every WAV file and measures duration, sample rate, channels,
     loudness, clipping and silence.
  3. Looks at the three rater columns: distribution, agreement (ICC).
  4. Guesses a "speaker group" from the filename (needed later so the
     same speaker never appears in both train and test).
  5. Saves tables, plots, a JSON summary and a Markdown report.

Run from the project root:
    python scripts/01_inspect_dataset.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib

matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def md5_of_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audio_stats(path: Path) -> dict:
    """Header info plus simple signal quality numbers. Never raises."""
    out = {"readable": False, "error": ""}
    try:
        info = sf.info(str(path))
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = x.mean(axis=1)
        n = len(mono)
        rms = float(np.sqrt(np.mean(mono**2))) if n else 0.0
        # silence = 25 ms frames quieter than -50 dBFS
        fr = int(0.025 * sr)
        if n >= fr:
            frames = mono[: (n // fr) * fr].reshape(-1, fr)
            frame_rms = np.sqrt(np.mean(frames**2, axis=1))
            silent_frac = float(np.mean(frame_rms < 10 ** (-50 / 20)))
        else:
            silent_frac = np.nan
        out.update(
            readable=True,
            sample_rate=int(sr),
            channels=int(info.channels),
            subtype=info.subtype,
            duration_s=n / sr,
            peak=float(np.max(np.abs(x))) if n else 0.0,
            rms_dbfs=20 * np.log10(rms) if rms > 0 else -120.0,
            clip_frac=float(np.mean(np.abs(x) >= 0.999)) if n else 0.0,
            silent_frac=silent_frac,
        )
    except Exception as e:  # corrupted / unsupported file
        out["error"] = str(e)[:120]
    return out


def guess_speaker_group(filename: str) -> str:
    """
    HEURISTIC ONLY. Filenames look like:
      audio__AlGore_20069469920.wav   -> 'AlGore'  (name_yearOffset)
      audio__BVGF-015.wav             -> 'BVGF'    (code-number)
      audio3__extra__B611-002.wav     -> 'B611'
    For the 'B611'-style codes we do not know if the code is one speaker or
    one recording session. Treating the code as the group is the SAFE choice
    (it can only make splits stricter, never leakier).
    """
    s = re.sub(r"^audio\d*__(extra__)?", "", filename)
    s = re.sub(r"\.wav$", "", s, flags=re.I)
    m = re.match(r"([A-Za-z]+)_\d{4}", s)  # name_year...
    if m:
        return m.group(1)
    return re.sub(r"-\d+$", "", s)  # code-number


def icc_all(R: np.ndarray) -> dict:
    """
    Intraclass correlation for an (n_subjects x k_raters) matrix
    (Shrout & Fleiss forms), using the two-way ANOVA formulas.
      ICC(2,1): absolute agreement, one rater      (strict)
      ICC(2,k): absolute agreement, mean of k      (reliability of the average)
      ICC(3,1): consistency, one rater             (ignores rater bias)
    """
    n, k = R.shape
    grand = R.mean()
    ss_rows = k * np.sum((R.mean(axis=1) - grand) ** 2)
    ss_cols = n * np.sum((R.mean(axis=0) - grand) ** 2)
    ss_total = np.sum((R - grand) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc2k = (msr - mse) / (msr + (msc - mse) / n)
    icc31 = (msr - mse) / (msr + (k - 1) * mse)
    return {"ICC(2,1)": float(icc21), "ICC(2,k)": float(icc2k), "ICC(3,1)": float(icc31)}


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main() -> None:
    out_dir = cfg.REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    warnings: list[str] = []

    # ---- 1. files exist -------------------------------------------------
    for p in (cfg.RAW_DIR, cfg.MAPPING_CSV, cfg.LABELS_CSV):
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}\nCheck RAW_DIR in config.py")

    mapping = pd.read_csv(cfg.MAPPING_CSV)
    labels = pd.read_csv(cfg.LABELS_CSV)
    wav_files = sorted(p.name for p in cfg.RAW_DIR.glob("*.wav"))

    summary["n_mapping_rows"] = len(mapping)
    summary["n_label_rows"] = len(labels)
    summary["n_wav_files"] = len(wav_files)

    # ---- 2. cross-checks -------------------------------------------------
    missing_wav = sorted(set(mapping.filename) - set(wav_files))
    unmapped_wav = sorted(set(wav_files) - set(mapping.filename))
    ids_no_label = sorted(set(mapping.audio_id) - set(labels.audio_id))
    labels_no_map = sorted(set(labels.audio_id) - set(mapping.audio_id))
    summary["mapping_rows_without_wav"] = len(missing_wav)
    summary["wav_without_mapping"] = len(unmapped_wav)
    summary["mapping_ids_without_label"] = len(ids_no_label)
    summary["label_ids_without_mapping"] = len(labels_no_map)
    pd.Series(missing_wav, name="filename").to_csv(out_dir / "missing_wav_files.csv", index=False)
    if missing_wav:
        warnings.append(
            f"{len(missing_wav)} of {len(mapping)} labelled rows have no WAV file "
            f"(listed in missing_wav_files.csv). Only {len(wav_files)} clips are usable."
        )
    if unmapped_wav:
        warnings.append(f"{len(unmapped_wav)} WAV files are not in id_mapping.csv.")

    # ---- 3. audio stats --------------------------------------------------
    print(f"Reading {len(wav_files)} WAV files ...")
    rows = []
    for i, name in enumerate(wav_files, 1):
        path = cfg.RAW_DIR / name
        st = audio_stats(path)
        st["filename"] = name
        st["md5"] = md5_of_file(path)
        rows.append(st)
        if i % 50 == 0:
            print(f"  {i}/{len(wav_files)}")
    audio = pd.DataFrame(rows)

    bad = audio[~audio.readable]
    summary["unreadable_files"] = int(len(bad))
    if len(bad):
        warnings.append(f"{len(bad)} audio files could not be read: {bad.filename.tolist()[:5]}")

    dup_groups = audio.groupby("md5").filename.apply(list)
    dup_groups = dup_groups[dup_groups.map(len) > 1]
    summary["exact_duplicate_audio_groups"] = int(len(dup_groups))
    if len(dup_groups):
        warnings.append(f"{len(dup_groups)} groups of byte-identical audio files: {dup_groups.tolist()[:3]}")

    # ---- 4. merge with labels -------------------------------------------
    df = audio.merge(mapping, on="filename", how="left").merge(labels, on="audio_id", how="left")
    df["speaker_group_guess"] = df.filename.map(guess_speaker_group)
    df["source_style"] = np.where(
        df.filename.str.match(r"^audio\d*__(extra__)?[A-Z]\w*-\d+\.wav$") & df.speaker_group_guess.str.match(r"^[A-Z]{1,4}\d{0,4}$"),
        "code_style (e.g. B611-002)",
        "name_style (e.g. AlGore_2006...)",
    )

    R = cfg.RATER_COLUMNS
    d = df.dropna(subset=R).copy()
    valid = d[R].where(d[R] > 0)  # 0 = "not sure" (confirmed by the dataset provider) -> treated as MISSING, not as lowest confidence
    d["rating_mean"] = valid.mean(axis=1)
    d["rating_median"] = valid.median(axis=1)
    d["rating_range"] = valid.max(axis=1) - valid.min(axis=1)
    df = df.merge(d[["filename", "rating_mean", "rating_median", "rating_range"]], on="filename", how="left")

    # ---- 5. summaries ----------------------------------------------------
    ok = df[df.readable]
    summary["duration_s"] = ok.duration_s.describe().round(2).to_dict()
    summary["total_hours"] = round(ok.duration_s.sum() / 3600, 3)
    summary["sample_rates"] = {str(k): int(v) for k, v in ok.sample_rate.value_counts().items()}
    summary["channels"] = {str(k): int(v) for k, v in ok.channels.value_counts().items()}
    summary["clips_shorter_than_5s"] = int((ok.duration_s < 5).sum())
    summary["clips_with_clipping_gt_0.1pct"] = int((ok.clip_frac > 0.001).sum())
    summary["clips_mostly_silent_gt_50pct"] = int((ok.silent_frac > 0.5).sum())
    summary["rms_dbfs"] = ok.rms_dbfs.describe().round(1).to_dict()

    vc = df.speaker_group_guess.value_counts()
    summary["speaker_groups_guess"] = {
        "n_groups": int(len(vc)),
        "groups_with_more_than_1_clip": int((vc > 1).sum()),
        "largest_group_size": int(vc.max()),
        "largest_groups": vc.head(8).to_dict(),
    }
    summary["source_style_counts"] = df.source_style.value_counts().to_dict()

    # label analysis
    label_summary = {}
    for c in R:
        label_summary[c] = {str(k): int(v) for k, v in d[c].value_counts().sort_index().items()}
    summary["rater_value_counts"] = label_summary
    summary["rater_pairwise_pearson"] = d[R].corr().round(3).to_dict()
    summary["rater_pairwise_spearman"] = d[R].corr(method="spearman").round(3).to_dict()
    summary["all_three_raters_identical_fraction"] = round(float((d[R].nunique(axis=1) == 1).mean()), 3)
    summary["rating_range_counts"] = {str(k): int(v) for k, v in d.rating_range.value_counts().sort_index().items()}
    summary["icc_all_labelled_clips"] = icc_all(d[R].to_numpy(float))
    present = d[d.readable]
    summary["n_clips_with_audio_and_labels"] = int(len(present))
    summary["icc_clips_with_audio"] = icc_all(present[R].to_numpy(float))
    summary["unsure_counts_by_rater"] = {c: int((d[c] == 0).sum()) for c in R}
    summary["clips_with_any_unsure"] = int((d[R] == 0).any(axis=1).sum())
    summary["clips_with_fewer_than_2_valid_ratings"] = int((d[R].gt(0).sum(axis=1) < 2).sum())
    all3 = present[present[R].gt(0).all(axis=1)]
    summary["n_clips_all_three_valid"] = int(len(all3))
    summary["icc_clips_with_audio_ratings_0_counted_as_a_score_NOT_RECOMMENDED"] = summary["icc_clips_with_audio"]
    summary["icc_valid_ratings_only"] = icc_all(all3[R].to_numpy(float))  # only clips where all three raters gave 1-3
    summary["rating_mean_counts"] = {str(k): int(v) for k, v in present.rating_mean.round(2).value_counts().sort_index().items()}
    summary["rating_scale_observed"] = [int(d[R].min().min()), int(d[R].max().max())]

    # does label depend on source style / sample rate? (possible shortcut)
    shortcut = present.groupby("source_style").rating_mean.agg(["count", "mean", "std"]).round(3)
    summary["rating_mean_by_source_style"] = shortcut.to_dict("index")
    sr_tab = present.groupby("sample_rate").rating_mean.agg(["count", "mean", "std"]).round(3)
    summary["rating_mean_by_sample_rate"] = {str(k): v for k, v in sr_tab.to_dict("index").items()}
    summary["sample_rate_vs_source_style"] = pd.crosstab(present.source_style, present.sample_rate).to_dict()

    if summary["rating_scale_observed"] == [0, 3]:
        warnings.append("Ratings are 1=low, 2=medium, 3=high confidence plus 0='not sure' (dataset provider's email). "
                        "0 is treated as MISSING, not as lowest confidence. This is not the 1-5 scale of the proposal.")
    if summary["icc_valid_ratings_only"]["ICC(2,1)"] < 0.5:
        warnings.append(
            f"Rater agreement is low: ICC(2,1) = {summary['icc_valid_ratings_only']['ICC(2,1)']:.2f} on the "
            f"{summary['n_clips_all_three_valid']} clips where all three raters gave 1-3 "
            "(proposal success criterion for the human ratings is ICC >= 0.50)."
        )
    top_class = max(label_summary["user2"].values()) / sum(label_summary["user2"].values())
    warnings.append(f"Strong ceiling effect: rater 2 gave '3' to {top_class:.0%} of clips.")

    # ---- 6. save tables --------------------------------------------------
    df.drop(columns=["md5"]).to_csv(out_dir / "dataset_master_table.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # ---- 7. plots --------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ok.duration_s.plot.hist(bins=25, ax=ax[0, 0], title="Clip duration (s)")
    ok.sample_rate.value_counts().plot.bar(ax=ax[0, 1], title="Sample rate (Hz)")
    ok.rms_dbfs.plot.hist(bins=25, ax=ax[0, 2], title="Loudness RMS (dBFS)")
    width = 0.25
    for j, c in enumerate(R):
        counts = d[c].value_counts().reindex([0, 1, 2, 3], fill_value=0)
        ax[1, 0].bar(np.arange(4) + j * width, counts.values, width, label=c)
    ax[1, 0].set_xticks(np.arange(4) + width)
    ax[1, 0].set_xticklabels([0, 1, 2, 3])
    ax[1, 0].set_title("Rating counts per rater")
    ax[1, 0].legend()
    present.rating_mean.round(2).value_counts().sort_index().plot.bar(ax=ax[1, 1], title="Mean of 3 raters")
    d.rating_range.value_counts().sort_index().plot.bar(ax=ax[1, 2], title="Rater disagreement (max - min)")
    plt.tight_layout()
    plt.savefig(out_dir / "overview.png", dpi=120)
    plt.close()

    # ---- 8. markdown report ---------------------------------------------
    md = ["# Dataset inspection report (auto-generated)\n"]
    md.append(f"- Label rows: **{summary['n_label_rows']}**, mapping rows: **{summary['n_mapping_rows']}**, WAV files found: **{summary['n_wav_files']}**")
    md.append(f"- Clips with audio AND labels: **{summary['n_clips_with_audio_and_labels']}**, total audio: **{summary['total_hours']} h**")
    md.append(f"- Duration (s): {summary['duration_s']}")
    md.append(f"- Sample rates: {summary['sample_rates']}, channels: {summary['channels']}")
    md.append(f"- ICC, clips where all three raters gave 1-3 (n={summary['n_clips_all_three_valid']}): {summary['icc_valid_ratings_only']}")
    md.append(f"- ICC if 0 ('not sure') were wrongly counted as a score (NOT recommended): {summary['icc_clips_with_audio']}")
    md.append(f"- Speaker groups (guess): {summary['speaker_groups_guess']['n_groups']}\n")
    md.append("## Warnings\n")
    md += [f"- {w}" for w in warnings]
    (out_dir / "report.md").write_text("\n".join(md))

    # ---- 9. console summary ---------------------------------------------
    print("\n" + "=" * 60)
    print(json.dumps({k: summary[k] for k in (
        "n_label_rows", "n_wav_files", "mapping_rows_without_wav", "n_clips_with_audio_and_labels",
        "total_hours", "sample_rates", "channels", "unreadable_files", "exact_duplicate_audio_groups",
        "rating_scale_observed", "icc_clips_with_audio", "n_clips_all_three_valid", "icc_valid_ratings_only",
        "clips_with_any_unsure", "unsure_counts_by_rater", "all_three_raters_identical_fraction")}, indent=2))
    print("\nWARNINGS:")
    for w in warnings:
        print("  -", w)
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
