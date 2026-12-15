"""Milestone 5 - model training (development run).

Models are compared with grouped cross-validation INSIDE the training split only.
The test split is not read here. The best model is refitted on all training rows
and saved together with a config file that records exactly what it was trained on.

Label note: scores are 1=low, 2=medium, 3=high confidence ("not sure" = 0 is ignored).
If cfg.LABEL_MEANING_CONFIRMED is False, every saved model is marked "development_only".
Passing cross-validation only makes a model a CANDIDATE ("candidate_passed_cv_test_pending").
It becomes "usable" only if Milestone 6 confirms it on the untouched test split.
"""
import json
import platform
from datetime import datetime, timezone

import joblib
import librosa
import numpy as np
import pandas as pd
import scipy
import sklearn
import soundfile as sf
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg


def candidate_models(seed: int):
    def pipe(est, scale):
        steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps + [("model", est)])

    c = {"mean_baseline": pipe(DummyRegressor(strategy="mean"), False)}
    for a in (1, 10, 100, 1000):
        c[f"ridge_alpha{a}"] = pipe(Ridge(alpha=a), True)
    for d in (3, 6):
        c[f"random_forest_depth{d}"] = pipe(
            RandomForestRegressor(n_estimators=300, max_depth=d, min_samples_leaf=5, random_state=seed, n_jobs=1), False)
    c["gradient_boosting"] = pipe(
        GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=seed), False)
    return c


def cv_status(label_confirmed: bool, beats_mean: bool, beats_source: bool) -> str:
    if not label_confirmed:
        return "development_only_label_meaning_unconfirmed"
    if beats_mean and beats_source:
        return "candidate_passed_cv_test_pending"
    return "not_better_than_baseline"


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    r = np.nan
    if len(y) > 2 and np.std(p) > 1e-12 and np.std(y) > 1e-12:
        r = float(stats.pearsonr(y, p)[0])
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err**2))), "Pearson_r": r}


def grouped_cv(model, X, y, folds):
    """Out-of-fold predictions. `folds` gives the fold number of each row (whole speaker groups)."""
    oof = np.full(len(y), np.nan)
    per_fold = []
    for k in sorted(np.unique(folds)):
        te = folds == k
        m = sklearn.base.clone(model).fit(X[~te], y[~te])
        oof[te] = m.predict(X[te])
        per_fold.append(metrics(y[te], oof[te])["MAE"])
    return oof, per_fold


def source_mean_baseline_oof(y, source, folds):
    """Shortcut baseline: predict the mean rating of the clip's recording source (learned on the other folds)."""
    oof = np.full(len(y), np.nan)
    for k in sorted(np.unique(folds)):
        te = folds == k
        means = pd.Series(y[~te]).groupby(source[~te]).mean()
        oof[te] = pd.Series(source[te]).map(means).fillna(y[~te].mean()).to_numpy()
    return oof


def run(verbose=True):
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    for p in (cfg.MODEL_TABLE_CSV, cfg.MODEL_DATA_DECISIONS_JSON):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run Milestone 4 first.")
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.EVAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(cfg.MODEL_TABLE_CSV)
    decisions = json.loads(cfg.MODEL_DATA_DECISIONS_JSON.read_text())
    features = decisions["selected_features"]
    train = table[table.split == "train"].reset_index(drop=True)   # the test split is NOT touched here
    X, y = train[features], train[cfg.TARGET_COLUMN].to_numpy(float)
    folds = train.cv_fold.to_numpy(int)
    source = train.source_style.to_numpy()

    rows, oofs = [], {}
    for name, model in candidate_models(cfg.SEED).items():
        oof, per_fold = grouped_cv(model, X, y, folds)
        oofs[name] = oof
        rows.append({"model": name, **metrics(y, oof), "MAE_fold_std": float(np.std(per_fold))})
    base_src = source_mean_baseline_oof(y, source, folds)
    oofs["source_mean_baseline"] = base_src
    rows.append({"model": "source_mean_baseline", **metrics(y, base_src), "MAE_fold_std": np.nan})
    cv = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    cv.round(4).to_csv(cfg.EVAL_REPORT_DIR / "training_cv_results.csv", index=False)

    real = cv[~cv.model.isin(["mean_baseline", "source_mean_baseline"])]
    best_name = real.iloc[0].model
    best = real.iloc[0]
    mean_mae = float(cv.loc[cv.model == "mean_baseline", "MAE"].iloc[0])
    src_mae = float(cv.loc[cv.model == "source_mean_baseline", "MAE"].iloc[0])
    beats_mean = bool(best.MAE < mean_mae)
    beats_src = bool(best.MAE < src_mae)

    final = sklearn.base.clone(candidate_models(cfg.SEED)[best_name]).fit(X, y)
    joblib.dump(final, cfg.MODEL_PATH)

    status = cv_status(cfg.LABEL_MEANING_CONFIRMED, beats_mean, beats_src)

    model_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": best_name,
        "model_file": cfg.MODEL_PATH.name,
        "target": cfg.TARGET_COLUMN,
        "target_description": "mean of the valid rater scores: 1=low, 2=medium, 3=high perceived confidence (0=not sure ignored)",
        "target_range": [1.0, 3.0],
        "features": features,
        "feature_ranges_train": {f: [float(X[f].min()), float(X[f].max())] for f in features},
        "training_rows": int(len(train)),
        "training_groups": int(train.speaker_group_guess.nunique()),
        "seed": cfg.SEED,
        "cv": {"n_folds": cfg.N_CV_FOLDS, "best_cv_MAE": float(best.MAE), "best_cv_RMSE": float(best.RMSE),
               "best_cv_pearson_r": None if pd.isna(best.Pearson_r) else float(best.Pearson_r),
               "mean_baseline_cv_MAE": mean_mae, "source_mean_baseline_cv_MAE": src_mae},
        "beats_mean_baseline_in_cv": beats_mean,
        "beats_source_mean_baseline_in_cv": beats_src,
        "validity": {"label_meaning_confirmed": bool(cfg.LABEL_MEANING_CONFIRMED), "status": status, "test_check": None},
        "audio_settings": {k: getattr(cfg, k) for k in (
            "TARGET_SR", "MIN_DURATION_S", "FRAME_LENGTH", "HOP_LENGTH", "PITCH_FMIN_HZ", "PITCH_FMAX_HZ",
            "PITCH_FRAME_LENGTH", "MIN_VOICED_FRAMES", "SPEECH_TOP_DB", "MIN_PAUSE_S", "WHISPER_MODEL")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "librosa": librosa.__version__,
                     "soundfile": sf.__version__},
    }
    # real clip-duration range of the training clips (used by inference warnings)
    man = pd.read_csv(cfg.MANIFEST_CSV)
    d = man[man.audio_id.isin(train.audio_id)].processed_duration_s
    model_config["training_audio_duration_range_s"] = [float(d.min()), float(d.max())]
    cfg.MODEL_CONFIG_PATH.write_text(json.dumps(model_config, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4))
    cv.sort_values("MAE", ascending=False).plot.barh(x="model", y="MAE", ax=ax, legend=False)
    ax.axvline(mean_mae, color="red", ls="--", label="mean baseline")
    ax.set_title("Grouped cross-validation MAE (training split only, lower is better)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(cfg.EVAL_REPORT_DIR / "training_cv_mae.png", dpi=110)
    plt.close()

    if verbose:
        print(cv.round(3).to_string(index=False))
        print(f"\nBest model: {best_name} | beats mean baseline: {beats_mean} | beats source-mean baseline: {beats_src}")
        print("Model status:", status)
    return model_config
