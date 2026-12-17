
import json
import os

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import KFold

from common import (
    load_config,
    load_confidetect,
    prepare_dataset,
    out_dir,
    write_run_info,
    bootstrap_ci,
    blocked_folds,
    majority_baseline_pred,
)


def macro_f1(y_true, y_pred, labels):
    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=labels,
            zero_division=0,
        )
    )


def make_rf(cfg, e1):
    return RandomForestClassifier(
        n_estimators=int(e1["rf_trees"]),
        min_samples_leaf=int(e1["rf_min_samples_leaf"]),
        class_weight="balanced",
        n_jobs=-1,
        random_state=int(cfg["seed"]),
    )


def validate_folds(folds, n_rows, n_folds, scheme):
    if len(folds) != n_folds:
        raise ValueError(
            f"{scheme} CV generated {len(folds)} folds, "
            f"but {n_folds} were requested."
        )

    test_counts = np.zeros(n_rows, dtype=int)

    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)

        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError(
                f"{scheme} fold {fold_number} has an empty train or test set."
            )

        if np.any(train_idx < 0) or np.any(train_idx >= n_rows):
            raise ValueError(
                f"{scheme} fold {fold_number} has invalid training indices."
            )

        if np.any(test_idx < 0) or np.any(test_idx >= n_rows):
            raise ValueError(
                f"{scheme} fold {fold_number} has invalid test indices."
            )

        if np.intersect1d(train_idx, test_idx).size:
            raise ValueError(
                f"{scheme} fold {fold_number} has overlapping train/test rows."
            )

        test_counts[test_idx] += 1

    if not np.all(test_counts == 1):
        raise ValueError(
            f"{scheme} CV must predict every row exactly once."
        )


def cv_predict(X, y, folds, cfg, e1):
    predictions = np.empty(len(y), dtype=object)
    predictions[:] = None

    for fold_number, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]

        if len(np.unique(y_train)) < 2:
            raise ValueError(
                f"Fold {fold_number} contains only one training class. "
                "This CV result cannot reliably evaluate classification."
            )

        imputer = SimpleImputer(strategy="median")

        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        if X_train.shape[1] == 0:
            raise ValueError("No usable features remain after preprocessing.")

        model = make_rf(cfg, e1)
        model.fit(X_train, y_train)

        predictions[test_idx] = model.predict(X_test)

    if any(value is None for value in predictions):
        raise RuntimeError("Some rows did not receive cross-validation predictions.")

    return predictions


def main():
    cfg = load_config()
    df = prepare_dataset(cfg, load_confidetect(cfg))
    output_dir = out_dir(cfg)

    e1 = cfg["e1"]
    target = cfg["target"]

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is missing.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    y_series = df[target]

    if y_series.isna().any():
        raise ValueError(
            f"Target column '{target}' contains missing labels. "
            "Resolve these before running cross-validation."
        )

    y = y_series.to_numpy()
    labels = sorted(np.unique(y).tolist())

    n_folds = int(e1["n_blocks"])

    if n_folds < 2 or n_folds > len(y):
        raise ValueError(
            f"n_blocks must be between 2 and the number of rows ({len(y)})."
        )

    if len(labels) < 2:
        raise ValueError("At least two target classes are required.")

    n_bootstrap = int(e1["n_bootstrap"])
    ci = float(e1["ci"])

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")

    if not 0 < ci < 1:
        raise ValueError("The confidence interval must be between 0 and 1.")

    feature_sets = cfg["feature_sets"]

    if not feature_sets:
        raise ValueError("No feature sets are configured.")

    base_predictions = majority_baseline_pred(y)

    base_f1 = macro_f1(y, base_predictions, labels)

    base_low, base_high = bootstrap_ci(
        lambda a, b: macro_f1(a, b, labels),
        y,
        base_predictions,
        n_bootstrap,
        ci,
        cfg["seed"],
    )

    rows = []
    confusions = {}

    for set_name, columns in feature_sets.items():
        missing = [
            column for column in columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Feature set '{set_name}' has missing columns: {missing}"
            )

        if not columns:
            raise ValueError(
                f"Feature set '{set_name}' contains no features."
            )

        X_df = df[columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        X_df = X_df.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        if X_df.isna().all(axis=0).any():
            unusable = X_df.columns[
                X_df.isna().all(axis=0)
            ].tolist()

            raise ValueError(
                f"Feature set '{set_name}' has entirely missing features: "
                f"{unusable}"
            )

        X = X_df.to_numpy(dtype=float)

        schemes = {
            "blocked": list(
                blocked_folds(len(y), n_folds)
            ),
            "shuffled": list(
                KFold(
                    n_splits=n_folds,
                    shuffle=True,
                    random_state=int(cfg["seed"]),
                ).split(X)
            ),
        }

        for scheme, folds in schemes.items():
            validate_folds(
                folds,
                len(y),
                n_folds,
                scheme,
            )

            predictions = cv_predict(
                X,
                y,
                folds,
                cfg,
                e1,
            )

            score = macro_f1(y, predictions, labels)

            low, high = bootstrap_ci(
                lambda a, b: macro_f1(a, b, labels),
                y,
                predictions,
                n_bootstrap,
                ci,
                cfg["seed"],
            )

            balanced_acc = float(
                balanced_accuracy_score(y, predictions)
            )

            confident_true = y == "Confident"
            confident_pred = predictions == "Confident"

            binary_f1 = float(
                f1_score(
                    confident_true,
                    confident_pred,
                    average="binary",
                    zero_division=0,
                )
            )

            rows.append({
                "dataset": "ConfiDetect",
                "feature_set": set_name,
                "n_features": len(columns),
                "cv": scheme,
                "n_folds": n_folds,
                "macro_f1": score,
                "ci_low": low,
                "ci_high": high,
                "balanced_accuracy": balanced_acc,
                "binary_confident_vs_rest_f1": binary_f1,
                "majority_macro_f1": base_f1,
                "majority_ci_low": base_low,
                "majority_ci_high": base_high,
                "beats_majority": bool(low > base_high),
                "status": "feasibility only",
            })

            confusions[f"{set_name}_{scheme}"] = {
                "labels": labels,
                "matrix": confusion_matrix(
                    y,
                    predictions,
                    labels=labels,
                ).tolist(),
            }

            print(
                f"{set_name:10s} {scheme:9s} "
                f"macro-F1 {score:.3f} "
                f"({low:.3f} to {high:.3f}) "
                f"majority {base_f1:.3f}"
            )

    results = pd.DataFrame(rows)

    results.to_csv(
        os.path.join(output_dir, "e1_confidetect.csv"),
        index=False,
    )

    with open(
        os.path.join(
            output_dir,
            "e1_confusion_matrices.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(confusions, file, indent=2)

    write_run_info(
        cfg,
        output_dir,
        {
            "script": "03_e1_blocked_cv.py",
            "n_rows": int(len(y)),
            "classes": labels,
        },
    )

    print("\nResults:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
