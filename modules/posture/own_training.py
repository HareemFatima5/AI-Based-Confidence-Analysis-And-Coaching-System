
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix
)

from window_features import base_feature_names, CD_FEATURES
from own_models import XGBStr


CD_COLS = ["cd_p_low", "cd_p_neutral", "cd_p_confident"]
CD_NAMES = ["Low", "Neutral", "Confident"]


def usable_features(df, cfg):
    max_nan = float(cfg["own"]["max_nan_share"])

    if not 0 <= max_nan <= 1:
        raise ValueError("own.max_nan_share must be between 0 and 1.")

    names = list(dict.fromkeys(base_feature_names(cfg) + CD_FEATURES))

    return [
        name
        for name in names
        if name in df.columns
        and df[name].isna().mean() <= max_nan
    ]


def feature_sets(df, cfg):
    feats = usable_features(df, cfg)

    base = [f for f in feats if f not in CD_FEATURES]
    cd = [f for f in feats if f in CD_FEATURES]

    sets = {}

    if base:
        sets["base"] = base

    if base and cd:
        sets["base_plus_confidetect"] = base + cd

    if cd:
        sets["confidetect_only"] = cd

    return sets


def make_model(name, seed, device="cpu"):
    imputer = (
        "imp",
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )
    )

    if name == "logreg":
        return Pipeline([
            imputer,
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.5,
                max_iter=3000,
                class_weight="balanced",
                random_state=seed
            ))
        ])

    if name == "rf":
        return Pipeline([
            imputer,
            ("clf", RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                max_depth=6,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed
            ))
        ])

    if name == "xgb":
        return Pipeline([
            imputer,
            ("clf", XGBStr(
                device=device,
                random_state=seed
            ))
        ])

    raise ValueError(f"Unknown model: {name}")


def available_models():
    names = ["logreg", "rf"]

    try:
        import xgboost
        names.append("xgb")
    except Exception:
        pass

    return names


def align_proba(proba, fitted_classes, classes):
    proba = np.asarray(proba, dtype=float)
    fitted_classes = list(fitted_classes)
    classes = list(classes)

    if proba.ndim != 2:
        raise ValueError("Probability output must be a two-dimensional array.")

    if proba.shape[1] != len(fitted_classes):
        raise ValueError("Probability columns do not match fitted classes.")

    out = np.zeros(
        (proba.shape[0], len(classes)),
        dtype=float
    )

    for j, class_name in enumerate(fitted_classes):
        if class_name not in classes:
            raise ValueError(
                f"Unexpected fitted class: {class_name}"
            )

        out[:, classes.index(class_name)] = proba[:, j]

    return out


def video_metrics(y_true, y_pred, classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0:
        raise ValueError("Cannot calculate metrics without videos.")

    if len(y_true) != len(y_pred):
        raise ValueError("True labels and predictions have different lengths.")

    present = [
        c for c in classes
        if c in set(y_true)
    ]

    return {
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=present,
                average="macro",
                zero_division=0
            )
        ),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        )
    }


def bootstrap_videos(y_true, y_pred, classes, n_boot, seed):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0:
        raise ValueError("Cannot bootstrap without videos.")

    if len(y_true) != len(y_pred):
        raise ValueError("True labels and predictions have different lengths.")

    if n_boot <= 0:
        raise ValueError("n_boot must be greater than zero.")

    rng = np.random.default_rng(seed)
    vals = []

    for _ in range(n_boot):
        idx = rng.integers(
            0,
            len(y_true),
            size=len(y_true)
        )

        sampled_true = y_true[idx]
        sampled_pred = y_pred[idx]

        present = [
            c for c in classes
            if c in set(sampled_true)
        ]

        score = f1_score(
            sampled_true,
            sampled_pred,
            labels=present,
            average="macro",
            zero_division=0
        )

        vals.append(score)

    return (
        float(np.percentile(vals, 2.5)),
        float(np.percentile(vals, 97.5))
    )


def leave_one_participant_out(
    df,
    features,
    model_name,
    classes,
    seed,
    device="cpu"
):
    required = ["participant", "label", "w_start"] + list(features)

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns required for LOPO: {missing}"
        )

    if not features:
        raise ValueError("No features were selected for training.")

    if df.empty:
        raise ValueError("The training dataset is empty.")

    parts = sorted(df["participant"].dropna().unique())

    rows = []

    for participant in parts:
        train = df[df["participant"] != participant]
        test = df[df["participant"] == participant]

        if train.empty or test.empty:
            continue

        if train["label"].nunique() < 2:
            continue

        model = make_model(
            model_name,
            seed,
            device
        )

        model.fit(
            train[features].values,
            train["label"].values
        )

        probabilities = model.predict_proba(
            test[features].values
        )

        fitted_classes = list(model.classes_)

        probabilities = align_proba(
            probabilities,
            fitted_classes,
            classes
        )

        part = pd.DataFrame(
            probabilities,
            columns=["p_" + c for c in classes],
            index=test.index
        )

        part["participant"] = participant
        part["label"] = test["label"].values
        part["w_start"] = test["w_start"].values

        rows.append(part)

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows).sort_index()


def evaluate_config(
    df,
    features,
    model_name,
    classes,
    seed,
    n_boot,
    device="cpu"
):
    win = leave_one_participant_out(
        df,
        features,
        model_name,
        classes,
        seed,
        device
    )

    if win.empty:
        raise ValueError(
            "LOPO produced no predictions. "
            "Check participant labels and class availability. "
            "At least two classes must remain in each training fold."
        )

    pcols = ["p_" + c for c in classes]

    if not all(col in win.columns for col in pcols):
        raise ValueError("LOPO output is missing probability columns.")

    probability_values = win[pcols].to_numpy(dtype=float)

    if not np.isfinite(probability_values).all():
        raise ValueError("LOPO produced NaN or infinite probabilities.")

    win["pred"] = [
        classes[i]
        for i in probability_values.argmax(axis=1)
    ]

    vid = (
        win.groupby("participant")
        .agg({
            **{c: "mean" for c in pcols},
            "label": "first"
        })
        .reset_index()
    )

    label_counts = (
        win.groupby("participant")["label"]
        .nunique()
    )

    if (label_counts > 1).any():
        raise ValueError(
            "A participant has multiple labels across their windows."
        )

    video_probabilities = vid[pcols].to_numpy(dtype=float)

    vid["pred"] = [
        classes[i]
        for i in video_probabilities.argmax(axis=1)
    ]

    vm = video_metrics(
        vid["label"].values,
        vid["pred"].values,
        classes
    )

    lo, hi = bootstrap_videos(
        vid["label"].values,
        vid["pred"].values,
        classes,
        n_boot,
        seed
    )

    present = [
        c for c in classes
        if c in set(win["label"])
    ]

    window_f1 = float(
        f1_score(
            win["label"],
            win["pred"],
            labels=present,
            average="macro",
            zero_division=0
        )
    )

    majority_label = (
        vid["label"]
        .value_counts()
        .idxmax()
    )

    majority_f1 = video_metrics(
        vid["label"].values,
        [majority_label] * len(vid),
        classes
    )["macro_f1"]

    cm = confusion_matrix(
        vid["label"],
        vid["pred"],
        labels=classes
    ).tolist()

    result = {
        "model": model_name,
        "n_features": len(features),
        "video_macro_f1": vm["macro_f1"],
        "video_f1_ci_low": lo,
        "video_f1_ci_high": hi,
        "video_accuracy": vm["accuracy"],
        "video_balanced_accuracy": vm["balanced_accuracy"],
        "window_macro_f1": window_f1,
        "majority_video_macro_f1": majority_f1,
        "n_videos": int(len(vid)),
        "n_windows": int(len(win))
    }

    return result, win, vid, cm


def confidetect_video_table(df):
    missing = [
        col for col in CD_COLS + ["participant", "label", "w_start"]
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing ConfiDetect columns: {missing}"
        )

    usable = df.dropna(
        subset=CD_COLS + ["participant", "label"]
    ).copy()

    if usable.empty:
        raise ValueError(
            "No rows have complete ConfiDetect probabilities."
        )

    probabilities = usable[CD_COLS].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "ConfiDetect probabilities contain infinite values."
        )

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(
            "ConfiDetect probabilities must be between 0 and 1."
        )

    usable["w_start"] = pd.to_numeric(
        usable["w_start"],
        errors="coerce"
    )

    g = (
        usable.groupby("participant")
        .agg({
            **{c: "mean" for c in CD_COLS},
            "label": "first",
            "w_start": "size"
        })
        .reset_index()
    )

    g = g.rename(
        columns={"w_start": "n_windows"}
    )

    label_counts = (
        usable.groupby("participant")["label"]
        .nunique()
    )

    if (label_counts > 1).any():
        raise ValueError(
            "A participant has multiple human labels."
        )

    g["cd_label"] = [
        CD_NAMES[i]
        for i in g[CD_COLS].values.argmax(axis=1)
    ]

    g["cd_score"] = (
        g["cd_p_confident"] - g["cd_p_low"]
    )

    return g


def confidetect_baseline(df, classes, n_boot, seed):
    from scipy.stats import spearmanr

    g = confidetect_video_table(df)

    y = g["label"].values
    predictions = g["cd_label"].values

    m = video_metrics(
        y,
        predictions,
        classes
    )

    lo, hi = bootstrap_videos(
        y,
        predictions,
        classes,
        n_boot,
        seed
    )

    majority_label = pd.Series(y).value_counts().idxmax()

    ordinal_values = {
        "Low": 1,
        "Neutral": 2,
        "Confident": 3
    }

    unknown_labels = [
        value for value in list(y) + list(predictions)
        if value not in ordinal_values
    ]

    if unknown_labels:
        raise ValueError(
            f"Unexpected labels in ConfiDetect evaluation: {unknown_labels}"
        )

    true_numeric = np.array(
        [ordinal_values[value] for value in y]
    )

    predicted_numeric = np.array(
        [ordinal_values[value] for value in predictions]
    )

    rho = float("nan")

    if (
        len(g) >= 3
        and np.std(true_numeric) > 0
        and g["cd_score"].std() > 0
    ):
        correlation_result = spearmanr(
            g["cd_score"].values,
            true_numeric
        )

        rho_value = getattr(
            correlation_result,
            "statistic",
            getattr(correlation_result, "correlation", np.nan)
        )

        rho = float(rho_value)

    result = {
        "n_videos": int(len(g)),
        "confidetect_video_macro_f1": m["macro_f1"],
        "ci_low": lo,
        "ci_high": hi,
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "majority_macro_f1": video_metrics(
            y,
            [majority_label] * len(y),
            classes
        )["macro_f1"],
        "mean_class_distance": float(
            np.mean(
                np.abs(
                    true_numeric - predicted_numeric
                )
            )
        ),
        "spearman_score_vs_label": rho,
        "predicted_counts": pd.Series(
            predictions
        ).value_counts().to_dict(),
        "label_counts": pd.Series(
            y
        ).value_counts().to_dict()
    }

    cm = confusion_matrix(
        y,
        predictions,
        labels=classes
    ).tolist()

    return result, g, cm
