"""Milestone 6 - model evaluation on the held-out test split.

This is the FIRST time the test split is used. Nothing here changes the model.
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance

import config as cfg
from confidence_audio.training import metrics
from confidence_audio.utils import icc_all, valid_ratings

MIN_N_FOR_R = 20  # do not report a correlation for fewer test clips than this


def final_status(previous: str, model_mae: float, mean_mae: float, source_mae: float) -> str:
    """The held-out test split decides. Only a model that passed cross-validation can become 'usable',
    and only if its test MAE is lower than BOTH the mean baseline and the recording-source baseline."""
    if previous in ("candidate_passed_cv_test_pending", "usable", "failed_test_evaluation"):
        return "usable" if (model_mae < mean_mae and model_mae < source_mae) else "failed_test_evaluation"
    return previous


def group_bootstrap(groups, y, preds: dict, n_boot=2000, seed=None):
    """95% intervals obtained by resampling whole speaker groups (not single clips)."""
    rng = np.random.RandomState(cfg.SEED if seed is None else seed)
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    res = {"mae_model_minus_mean": [], "mae_model_minus_source": [], "r_model": []}
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        ix = np.concatenate([idx_by[g] for g in pick])
        m = metrics(y[ix], preds["model"][ix])
        res["mae_model_minus_mean"].append(m["MAE"] - metrics(y[ix], preds["mean_baseline"][ix])["MAE"])
        res["mae_model_minus_source"].append(m["MAE"] - metrics(y[ix], preds["source_mean_baseline"][ix])["MAE"])
        res["r_model"].append(m["Pearson_r"])
    out = {}
    for k, v in res.items():
        v = np.array(v, float)
        v = v[~np.isnan(v)]
        out[k] = {"mean": float(v.mean()), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} if len(v) else None
    return out


def run(verbose=True):
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    for p in (cfg.MODEL_PATH, cfg.MODEL_CONFIG_PATH, cfg.MODEL_TABLE_CSV):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run Milestones 4 and 5 first.")
    out = cfg.EVAL_REPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    model = joblib.load(cfg.MODEL_PATH)
    mc = json.loads(cfg.MODEL_CONFIG_PATH.read_text())
    features = mc["features"]
    table = pd.read_csv(cfg.MODEL_TABLE_CSV)
    train, test = table[table.split == "train"], table[table.split == "test"].reset_index(drop=True)
    y = test[cfg.TARGET_COLUMN].to_numpy(float)
    groups = test.speaker_group_guess.to_numpy()

    # ---- predictions of the model and of the baselines (all fitted on TRAIN only)
    src_means = train.groupby("source_style")[cfg.TARGET_COLUMN].mean()
    preds = {
        "model": model.predict(test[features]),
        "mean_baseline": np.full(len(test), train[cfg.TARGET_COLUMN].mean()),
        "median_baseline": np.full(len(test), train[cfg.TARGET_COLUMN].median()),
        "source_mean_baseline": test.source_style.map(src_means).to_numpy(float),
        "always_predict_3.0": np.full(len(test), 3.0),
    }
    pred_df = test[["audio_id", "speaker_group_guess", "source_style", cfg.TARGET_COLUMN]].copy()
    for k, v in preds.items():
        pred_df[f"pred_{k}"] = v
    pred_df["abs_error_model"] = (pred_df.pred_model - y).abs()
    pred_df.round(4).to_csv(out / "test_predictions.csv", index=False)

    # ---- overall and per-source metrics
    rows = []
    for name, p in preds.items():
        m = metrics(y, p)
        if len(y) < MIN_N_FOR_R:
            m["Pearson_r"] = np.nan
        rows.append({"predictor": name, "subset": "all_test", "n": len(y), **m})
        for src in sorted(test.source_style.unique()):
            mask = (test.source_style == src).to_numpy()
            mm = metrics(y[mask], p[mask])
            if mask.sum() < MIN_N_FOR_R:
                mm["Pearson_r"] = np.nan
            rows.append({"predictor": name, "subset": src, "n": int(mask.sum()), **mm})
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "test_metrics.csv", index=False)

    boot = group_bootstrap(groups, y, preds)

    # ---- context: label noise, ceiling effect
    vr = valid_ratings(table, cfg.RATER_COLUMNS, cfg.UNSURE_VALUE).to_numpy(float)   # 0 = "not sure" -> missing
    errs = []
    for j in range(vr.shape[1]):
        others = pd.DataFrame(np.delete(vr, j, axis=1)).mean(axis=1).to_numpy()
        ok_rows = ~np.isnan(vr[:, j]) & ~np.isnan(others)
        errs.append(np.mean(np.abs(vr[ok_rows, j] - others[ok_rows])))
    human = float(np.mean(errs))
    all_valid = vr[~np.isnan(vr).any(axis=1)]
    n_icc = int(len(all_valid))
    icc = icc_all(all_valid)
    ceiling = {
        "share_test_rating_mean_ge_2.67": float((y >= 2.67).mean()),
        "share_train_rating_mean_ge_2.67": float((train[cfg.TARGET_COLUMN] >= 2.67).mean()),
        "model_prediction_std": float(np.std(preds["model"])),
        "actual_rating_std": float(np.std(y)),
    }

    # ---- plots
    fig, ax = plt.subplots(figsize=(5.5, 5))
    jitter = np.random.RandomState(cfg.SEED).uniform(-0.03, 0.03, len(y))
    for src, c in zip(sorted(test.source_style.unique()), ("tab:orange", "tab:blue")):
        mk = (test.source_style == src).to_numpy()
        ax.scatter(y[mk] + jitter[mk], preds["model"][mk], c=c, label=f"{src.split(' ')[0]} (n={mk.sum()})", alpha=0.8)
    ax.plot([1, 3], [1, 3], "k--", lw=1)
    ax.set_xlabel("actual mean rating (1-3)")
    ax.set_ylabel("model prediction")
    ax.set_title("Test split: prediction vs actual")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "test_pred_vs_actual.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    (preds["model"] - y).tolist()
    ax[0].hist(preds["model"] - y, bins=15)
    ax[0].set_title("Model residuals (prediction - actual)")
    piv = res[res.subset != "all_test"].pivot(index="subset", columns="predictor", values="MAE")
    piv[["model", "mean_baseline", "source_mean_baseline"]].plot.bar(ax=ax[1])
    ax[1].set_title("Test MAE per recording source")
    ax[1].set_xticklabels([s.split(" ")[0] for s in piv.index], rotation=0)
    plt.tight_layout()
    plt.savefig(out / "test_errors.png", dpi=110)
    plt.close()

    worst = pred_df.sort_values("abs_error_model", ascending=False).head(10)
    worst.round(3).to_csv(out / "test_worst_errors.csv", index=False)

    imp = permutation_importance(model, test[features], y, scoring="neg_mean_absolute_error",
                                 n_repeats=30, random_state=cfg.SEED)
    pd.DataFrame({"feature": features, "importance_MAE_increase": imp.importances_mean, "std": imp.importances_std}) \
        .sort_values("importance_MAE_increase", ascending=False).round(4).to_csv(out / "test_permutation_importance_EXPLORATORY.csv", index=False)

    # ---- criteria from the proposal
    allm = res[res.subset == "all_test"].set_index("predictor")
    m_mae, b_mae, s_mae = allm.loc["model", "MAE"], allm.loc["mean_baseline", "MAE"], allm.loc["source_mean_baseline", "MAE"]
    criteria = {
        "ICC >= 0.50 (human raters)": {
            "applies_to": "the human labels of THIS dataset (3 raters, 1-3 scale, 'not sure' ignored), not to the model",
            "measured": icc,
            "n_clips_all_three_valid": n_icc,
            "verdict": f"single-rater ICC(2,1) = {icc['ICC(2,1)']:.2f} -> {'met' if icc['ICC(2,1)'] >= 0.5 else 'NOT met'}; "
                       f"ICC(2,k) of the mean of 3 raters = {icc['ICC(2,k)']:.2f} -> {'met' if icc['ICC(2,k)'] >= 0.5 else 'NOT met'}. "
                       f"(computed on the {n_icc} clips where all three raters gave 1-3). The proposal's own 2-rater, 1-5 scale protocol has not been run on this dataset.",
        },
        "Pearson r >= 0.50 and MAE <= 0.7 (1-5 scale)": {
            "applies_to": "the complete fusion model on the team's OWN 1-5 rated interviews (experiments E2/E3)",
            "audio_module_status": "NOT evaluated here. This audio-only model uses a different dataset (short TED-LIUM / SEP-28k excerpts) and a 1-3 scale, "
                                   "not interview recordings rated 1-5, so the thresholds cannot be applied or claimed. Our MAE is in 1-3 units.",
            "measured_audio_only_dev_model": {"MAE_1_3_scale": float(m_mae),
                                              "Pearson_r": None if pd.isna(allm.loc['model', 'Pearson_r']) else float(allm.loc['model', 'Pearson_r'])},
        },
    }
    new_status = final_status(mc["validity"]["status"], float(m_mae), float(b_mae), float(s_mae))
    mc["validity"]["test_check"] = {"model_MAE": float(m_mae), "mean_baseline_MAE": float(b_mae),
                                    "source_mean_baseline_MAE": float(s_mae), "n_test": int(len(y)),
                                    "passed": bool(m_mae < b_mae and m_mae < s_mae)}
    mc["validity"]["status"] = new_status
    cfg.MODEL_CONFIG_PATH.write_text(json.dumps(mc, indent=2))   # only the status fields change; the model itself is untouched
    findings = []
    findings.append(f"FINAL MODEL STATUS after the test split: {new_status}.")
    findings.append(f"Model MAE {m_mae:.3f} vs mean-baseline MAE {b_mae:.3f} vs source-mean-baseline MAE {s_mae:.3f} (1-3 scale, n={len(y)} test clips).")
    ci = boot["mae_model_minus_mean"]
    if ci:
        findings.append(f"MAE(model) - MAE(mean baseline) = {ci['mean']:.3f}, 95% group-bootstrap interval [{ci['ci95'][0]:.3f}, {ci['ci95'][1]:.3f}] "
                        f"({'interval includes 0: no reliable improvement' if ci['ci95'][0] <= 0 <= ci['ci95'][1] else 'interval excludes 0'}).")
    findings.append("Model beats the source-mean baseline on test." if m_mae < s_mae else
                    "Model does NOT beat the simple 'recording source only' baseline: possible recording-source shortcut / no extra signal from audio features.")
    findings.append(f"Ceiling effect: {ceiling['share_test_rating_mean_ge_2.67']:.0%} of test clips have mean rating >= 2.67.")
    findings.append(f"Typical single-rater disagreement with the other two raters: MAE = {human:.2f} (a floor for how well any model can match one rater).")
    sp = json.loads((cfg.FEATURE_REPORT_DIR / "analysis_summary.json").read_text())
    findings.append(f"Features alone predict the recording source with grouped-CV AUC = {sp['source_predictability_from_features']['auc_grouped_cv']:.2f}.")
    findings.append(f"Test set has {test.speaker_group_guess.nunique()} guessed speaker groups; only "
                    f"{int((test.source_style.str.startswith('code')).sum())} code-style clips from "
                    f"{test[test.source_style.str.startswith('code')].speaker_group_guess.nunique()} group(s), so per-source results for that source are very uncertain.")

    summary = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "model": mc["model_name"], "model_status": mc["validity"]["status"], "n_test": int(len(test)),
               "metrics_all_test": allm.round(4).reset_index().to_dict("records"),
               "group_bootstrap_95": boot, "human_single_rater_vs_others_MAE": human, "icc_all_labels": icc,
               "ceiling_effect": ceiling, "proposal_criteria": criteria, "findings": findings}
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    md = ["# Model evaluation (auto-generated)\n", f"Model: **{mc['model_name']}** | status: **{mc['validity']['status']}**\n",
          "## Findings", *[f"- {f}" for f in findings], "\n## Proposal criteria",
          f"- ICC >= 0.50: {criteria['ICC >= 0.50 (human raters)']['verdict']}",
          f"- Pearson r >= 0.50 and MAE <= 0.7: {criteria['Pearson r >= 0.50 and MAE <= 0.7 (1-5 scale)']['audio_module_status']}"]
    (out / "evaluation_report.md").write_text("\n".join(md))
    if verbose:
        print(res[res.subset == "all_test"].round(3).to_string(index=False))
        print()
        for f in findings:
            print("-", f)
    return summary
