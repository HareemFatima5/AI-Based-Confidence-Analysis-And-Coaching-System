"""Milestone 4 - feature analysis and model-ready data.

Rules that keep this step honest:
  * Feature selection uses NO ratings (only missing values, constant values and
    feature-to-feature correlation), so the labels cannot leak into the selection.
  * Nothing is deleted silently: every dropped feature and every excluded sample is logged.
  * Labels are never changed. Outliers are flagged, not removed.
  * Splits are made by (guessed) speaker group, separately inside each recording source,
    with a fixed seed. The test split is only used in Milestone 6.
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
from confidence_audio.features import ACOUSTIC_FEATURES, FEATURE_NAMES
from confidence_audio.utils import icc_all, valid_ratings

# Order = preference when two features are almost the same (more interpretable / less length-dependent first).
FEATURE_PRIORITY = [
    "f0_std_semitones", "energy_std_db", "voiced_ratio_active", "pause_ratio", "pauses_per_min",
    "pause_mean_s", "pause_max_s", "syllable_rate_proxy_per_s", "speech_span_s",
    "speech_rate_wpm", "fillers_per_min", "f0_mean_hz", "f0_range_hz", "f0_std_hz", "voiced_ratio",
]
POLICY_EXCLUDED = {
    "energy_mean_db": "depends on microphone gain and distance (recording-source shortcut risk)",
    "duration_s": "set by how the clips were cut, not by speaker behaviour",
    "active_speech_s": "raw duration, grows with clip length",
    "pause_count": "raw count, grows with clip length (pauses_per_min is used instead)",
    "pause_total_s": "raw duration, grows with clip length (pause_ratio is used instead)",
    "word_count": "raw count, grows with clip length (speech_rate_wpm is used instead)",
    "filler_count": "raw count, grows with clip length (fillers_per_min is used instead)",
}
ID_COLUMNS = ["audio_id", "original_filename", "processed_path", "speaker_group_guess", "speaker_group_status",
              "source_style", "probable_corpus", "original_sr"]


# ---------------------------------------------------------------- joining
def load_joined():
    for p in (cfg.MANIFEST_CSV, cfg.FEATURES_CSV):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run Milestones 2 and 3 first.")
    manifest = pd.read_csv(cfg.MANIFEST_CSV)
    feats = pd.read_csv(cfg.FEATURES_CSV)
    joined = manifest.merge(feats, on="audio_id", how="left")
    usable = (joined.status == "ok") & (joined.extraction_status == "ok") & (joined.label_status == "ok")
    return joined, usable


# ---------------------------------------------------------------- feature selection (label-free)
def select_features(df: pd.DataFrame):
    log, kept = [], []
    for name in FEATURE_NAMES:
        if name in POLICY_EXCLUDED:
            log.append((name, "dropped", f"policy: {POLICY_EXCLUDED[name]}"))
    for name in FEATURE_PRIORITY:
        if name not in df or df[name].isna().all():
            log.append((name, "dropped", "no values (needs Whisper)" if name in ("speech_rate_wpm", "fillers_per_min") else "no values"))
            continue
        miss = df[name].isna().mean()
        if miss > cfg.MAX_MISSING_FRACTION:
            log.append((name, "dropped", f"missing {miss:.0%} > {cfg.MAX_MISSING_FRACTION:.0%}"))
            continue
        if df[name].nunique() <= 1 or float(df[name].std()) < 1e-9:
            log.append((name, "dropped", "near-constant"))
            continue
        clash = None
        for k in kept:
            rho = df[[name, k]].corr(method="spearman").iloc[0, 1]
            if abs(rho) > cfg.CORRELATION_LIMIT:
                clash = (k, rho)
                break
        if clash:
            log.append((name, "dropped", f"|Spearman|={abs(clash[1]):.2f} with kept feature {clash[0]}"))
        else:
            kept.append(name)
            log.append((name, "kept", f"missing {miss:.0%}"))
    return kept, pd.DataFrame(log, columns=["feature", "decision", "reason"])


# ---------------------------------------------------------------- splits
def assign_split(df: pd.DataFrame, test_fraction=None, seed=None) -> pd.Series:
    """Hold out whole speaker groups, separately inside each recording source."""
    test_fraction = cfg.TEST_FRACTION if test_fraction is None else test_fraction
    rng = np.random.RandomState(cfg.SEED if seed is None else seed)
    split = pd.Series("train", index=df.index)
    for _, sub in df.groupby("source_style"):
        groups = np.array(sorted(sub.speaker_group_guess.unique()))
        rng.shuffle(groups)
        n_test = max(1, int(round(test_fraction * len(groups))))
        is_test = sub.speaker_group_guess.isin(groups[:n_test])
        split.loc[sub.index[is_test]] = "test"
    return split


def assign_group_folds(groups: pd.Series, n_folds=None, seed=None) -> pd.Series:
    """Balanced folds where every group lives in exactly one fold."""
    n_folds = n_folds or cfg.N_CV_FOLDS
    rng = np.random.RandomState(cfg.SEED if seed is None else seed)
    sizes = groups.value_counts()
    names = np.array(sorted(sizes.index))
    rng.shuffle(names)
    names = sorted(names, key=lambda g: -sizes[g])  # stable: big groups first, ties stay shuffled
    totals = [0] * n_folds
    fold_of = {}
    for g in names:
        k = int(np.argmin(totals))
        fold_of[g] = k
        totals[k] += int(sizes[g])
    return groups.map(fold_of)


# ---------------------------------------------------------------- analysis
def robust_outlier_counts(df, cols):
    rows = []
    for c in cols:
        x = df[c].dropna()
        med = x.median()
        mad = (x - med).abs().median()
        if mad < 1e-12:
            rows.append((c, 0, np.nan))
            continue
        z = 0.6745 * (x - med) / mad
        rows.append((c, int((z.abs() > 3.5).sum()), float(z.abs().max())))
    return pd.DataFrame(rows, columns=["feature", "n_outliers_robust_z_gt_3.5", "max_abs_robust_z"])


def source_predictability(model_df, features):
    """Label-free shortcut test: can the features alone tell the recording source?"""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    folds = assign_group_folds(model_df.speaker_group_guess)
    y = (model_df.source_style.str.startswith("code")).astype(int).to_numpy()
    X = model_df[features]
    oof = np.full(len(model_df), np.nan)
    for k in sorted(folds.unique()):
        te = (folds == k).to_numpy()
        if len(np.unique(y[~te])) < 2:
            continue
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
        pipe.fit(X[~te], y[~te])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    auc = float(roc_auc_score(y[ok], oof[ok])) if len(np.unique(y[ok])) == 2 else np.nan
    return {"auc_grouped_cv": auc, "n_scored": int(ok.sum()), "n_code_style": int(y.sum())}


def run(verbose=True):
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    out = cfg.FEATURE_REPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    joined, usable = load_joined()
    df = joined[usable].copy().reset_index(drop=True)

    excluded = joined[~usable][["audio_id", "original_filename", "status", "failure_reason", "extraction_status", "label_status"]].copy()
    excluded["reason"] = np.where(excluded.status != "ok", excluded.failure_reason.astype(str),
                                  np.where(excluded.extraction_status != "ok", "feature_extraction_failed",
                                           "label:" + excluded.label_status.astype(str)))
    excluded.to_csv(out / "excluded_samples.csv", index=False)

    # ---- label-free feature selection, splits
    selected, sel_log = select_features(df)
    sel_log.to_csv(out / "feature_selection_log.csv", index=False)
    df["split"] = assign_split(df)
    df["cv_fold"] = np.nan
    tr = df.split == "train"
    df.loc[tr, "cv_fold"] = assign_group_folds(df.loc[tr, "speaker_group_guess"]).to_numpy()

    # ---- leakage checks
    g_split = df.groupby("speaker_group_guess").split.nunique()
    g_fold = df[tr].groupby("speaker_group_guess").cv_fold.nunique()
    g_src = df.groupby("speaker_group_guess").source_style.nunique()
    leakage = {
        "groups_in_both_train_and_test": int((g_split > 1).sum()),
        "groups_in_more_than_one_cv_fold": int((g_fold > 1).sum()),
        "groups_in_more_than_one_source": int((g_src > 1).sum()),
        "n_groups": int(df.speaker_group_guess.nunique()),
        "largest_group_share": float(df.speaker_group_guess.value_counts(normalize=True).iloc[0]),
        "split_counts": df.split.value_counts().to_dict(),
        "split_by_source": pd.crosstab(df.source_style, df.split).to_dict(),
        "groups_in_test_by_source": df[df.split == "test"].groupby("source_style").speaker_group_guess.nunique().to_dict(),
        "note": "speaker groups are guessed from filenames and are UNVERIFIED",
    }
    assert leakage["groups_in_both_train_and_test"] == 0 and leakage["groups_in_more_than_one_cv_fold"] == 0, "group leakage!"

    # ---- analysis tables
    cand = [c for c in ACOUSTIC_FEATURES + ["word_count", "speech_rate_wpm", "filler_count", "fillers_per_min"] if df[c].notna().any()]
    miss = pd.DataFrame({"feature": FEATURE_NAMES, "n_missing": [int(df[c].isna().sum()) for c in FEATURE_NAMES],
                         "pct_missing": [round(100 * df[c].isna().mean(), 1) for c in FEATURE_NAMES]})
    miss.to_csv(out / "analysis_missing_values.csv", index=False)
    robust_outlier_counts(df, cand).to_csv(out / "analysis_outliers.csv", index=False)

    corr = df[cand].corr(method="spearman")
    corr.round(3).to_csv(out / "analysis_feature_correlations.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(cand)))
    ax.set_xticklabels(cand, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cand)))
    ax.set_yticklabels(cand, fontsize=7)
    plt.colorbar(im)
    ax.set_title("Spearman correlation between features (all usable clips, no ratings)")
    plt.tight_layout()
    plt.savefig(out / "analysis_feature_correlations.png", dpi=110)
    plt.close()

    # feature vs rating on TRAIN rows only (the test split stays untouched)
    rows = []
    trdf = df[tr]
    for c in selected:
        rho, p = stats.spearmanr(trdf[c], trdf[cfg.TARGET_COLUMN], nan_policy="omit")
        rows.append((c, float(rho), float(p), int(trdf[c].notna().sum())))
    fr = pd.DataFrame(rows, columns=["feature", "spearman_rho_with_rating_mean", "p_value", "n"])
    fr["p_bonferroni"] = (fr.p_value * len(fr)).clip(upper=1.0)
    fr.round(4).to_csv(out / "analysis_feature_vs_rating_TRAIN_ONLY.csv", index=False)

    # the same correlations INSIDE each recording source (is the link just a source difference?)
    rows = []
    for src, sub in trdf.groupby("source_style"):
        for c in selected:
            if len(sub) >= 20 and sub[c].nunique() > 1:
                rho, p = stats.spearmanr(sub[c], sub[cfg.TARGET_COLUMN], nan_policy="omit")
                rows.append((src.split(" ")[0], c, float(rho), float(p), int(sub[c].notna().sum())))
    pd.DataFrame(rows, columns=["source", "feature", "spearman_rho_with_rating_mean", "p_value", "n"]).round(4).to_csv(
        out / "analysis_feature_vs_rating_within_source_TRAIN_ONLY.csv", index=False)

    # recording-source differences (features only)
    code = df.source_style.str.startswith("code")
    rows = []
    for c in selected + ["energy_mean_db"]:
        a, b = df.loc[code, c].dropna(), df.loc[~code, c].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append((c, float(a.mean()), float(b.mean()), float(1 - 2 * u / (len(a) * len(b))), float(p)))
    sd = pd.DataFrame(rows, columns=["feature", "mean_code_style", "mean_name_style", "rank_biserial_effect", "p_value"])
    sd.round(4).to_csv(out / "analysis_source_differences.csv", index=False)
    show = selected[:8]
    fig, ax = plt.subplots(2, 4, figsize=(15, 6))
    for a, c in zip(ax.ravel(), show):
        a.boxplot([df.loc[code, c].dropna(), df.loc[~code, c].dropna()], tick_labels=["code_style", "name_style"])
        a.set_title(c, fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "analysis_by_source.png", dpi=110)
    plt.close()

    sp = source_predictability(df, selected)
    rater = valid_ratings(df, cfg.RATER_COLUMNS, cfg.UNSURE_VALUE).dropna().to_numpy(float)   # clips where all three gave 1-3
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_usable": int(len(df)), "rows_excluded": int(len(excluded)),
        "selected_features": selected,
        "rating_mean_distribution": {str(k): int(v) for k, v in df[cfg.TARGET_COLUMN].round(2).value_counts().sort_index().items()},
        "rating_mean_by_source": df.groupby("source_style")[cfg.TARGET_COLUMN].agg(["count", "mean", "std"]).round(3).to_dict("index"),
        "rater_icc_all_three_valid": icc_all(rater),
        "n_clips_all_three_valid": int(len(rater)),
        "n_usable_clips_with_any_unsure": int((df.n_unsure > 0).sum()),
        "source_predictability_from_features": sp,
        "leakage_checks": leakage,
    }
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # ---- model-ready table
    table_cols = ID_COLUMNS + cfg.RATER_COLUMNS + [cfg.TARGET_COLUMN, "split", "cv_fold"] + selected
    table = df[table_cols]
    table.to_csv(cfg.MODEL_TABLE_CSV, index=False)
    decisions = {
        "created_utc": summary["created_utc"],
        "target": cfg.TARGET_COLUMN,
        "target_note": "mean of the valid rater scores (1=low, 2=medium, 3=high); 0='not sure' is ignored; clips need >= 2 valid ratings",
        "selected_features": selected,
        "feature_decisions_file": "reports/features/feature_selection_log.csv",
        "samples_in_table": int(len(table)),
        "samples_excluded": excluded.reason.value_counts().to_dict(),
        "labels_modified": False, "outliers_removed": False,
        "missing_feature_values": "kept as NaN; imputed with the training median inside the model pipeline",
        "split": {"method": "whole speaker groups held out separately inside each recording source",
                  "test_fraction_of_groups": cfg.TEST_FRACTION, "seed": cfg.SEED, "counts": leakage["split_counts"]},
        "cv": {"method": "balanced group folds on the training split", "n_folds": cfg.N_CV_FOLDS},
        "speaker_group_status": "UNVERIFIED (guessed from filenames)",
    }
    cfg.MODEL_DATA_DECISIONS_JSON.write_text(json.dumps(decisions, indent=2))

    md = ["# Feature analysis and model data (auto-generated)\n",
          f"- Usable samples: **{len(df)}**; excluded (logged in excluded_samples.csv): **{len(excluded)}**",
          f"- Selected features ({len(selected)}): {', '.join(selected)}",
          f"- Split counts: {leakage['split_counts']}; test speaker-groups per source: {leakage['groups_in_test_by_source']}",
          f"- Group leakage checks: train/test overlap = {leakage['groups_in_both_train_and_test']}, multi-fold groups = {leakage['groups_in_more_than_one_cv_fold']}",
          f"- Rater ICC (only clips where all three raters gave 1-3, n={summary['n_clips_all_three_valid']}): {summary['rater_icc_all_three_valid']}",
          f"- Can the features alone predict the recording source? grouped-CV AUC = {sp['auc_grouped_cv']:.2f} (0.5 = no, 1.0 = perfectly)",
          "- Feature-vs-rating correlations use TRAIN rows only; the test split is untouched.",
          "- Speaker groups are filename guesses (UNVERIFIED)."]
    (out / "analysis_report.md").write_text("\n".join(md))
    if verbose:
        print("Selected features:", selected)
        print("Split counts:", leakage["split_counts"], "| by source:", leakage["split_by_source"])
        print("Leakage checks:", {k: v for k, v in leakage.items() if k.startswith("groups_in")})
        print("Source predictable from features? AUC =", round(sp["auc_grouped_cv"], 3))
    return table
