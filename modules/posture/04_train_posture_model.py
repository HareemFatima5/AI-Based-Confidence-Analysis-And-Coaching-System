
import json
import os

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from common import (
    load_config,
    load_confidetect,
    prepare_dataset,
    out_dir,
    model_dir,
    write_run_info,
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


def make_model(cfg):
    e1 = cfg["e1"]

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=int(e1["rf_trees"]),
                min_samples_leaf=int(e1["rf_min_samples_leaf"]),
                class_weight="balanced",
                n_jobs=-1,
                random_state=int(cfg["seed"]),
            ),
        ),
    ])


def evaluate_blocked_cv(X, y, labels, cfg):
    n_folds = int(cfg["e1"]["n_blocks"])

    if n_folds < 2 or n_folds > len(y):
        raise ValueError("Invalid number of blocked CV folds.")

    predictions = np.empty(len(y), dtype=object)
    predictions[:] = None

    folds = list(blocked_folds(len(y), n_folds))

    for fold_number, (train_idx, test_idx) in enumerate(
        folds,
        start=1,
    ):
        if len(np.unique(y[train_idx])) < 2:
            raise ValueError(
                f"Blocked fold {fold_number} has fewer than two "
                "training classes."
            )

        model = make_model(cfg)
        model.fit(X[train_idx], y[train_idx])

        predictions[test_idx] = model.predict(X[test_idx])

    if any(value is None for value in predictions):
        raise RuntimeError(
            "Some rows did not receive blocked CV predictions."
        )

    score = macro_f1(y, predictions, labels)

    baseline_predictions = majority_baseline_pred(y)
    baseline_score = macro_f1(
        y,
        baseline_predictions,
        labels,
    )

    return {
        "evaluation_method": "blocked_row_level_cross_validation",
        "evaluation_unit": "individual_dataset_rows",
        "participant_independent": False,
        "blocked_cv_macro_f1": score,
        "majority_macro_f1": baseline_score,
        "n_folds": n_folds,
    }


def json_safe(value):
    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def main():
    cfg = load_config()

    df = prepare_dataset(
        cfg,
        load_confidetect(cfg),
    )

    model_directory = model_dir(cfg)
    output_directory = out_dir(cfg)

    set_name = cfg["deployed_feature_set"]

    if set_name not in cfg["feature_sets"]:
        raise ValueError(
            f"Unknown deployed feature set: {set_name}"
        )

    columns = cfg["feature_sets"][set_name]

    if not columns:
        raise ValueError(
            f"Feature set '{set_name}' is empty."
        )

    target = cfg["target"]

    required = columns + [target]
    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("The training dataset is empty.")

    if df[target].isna().any():
        raise ValueError(
            "Target labels contain missing values."
        )

    y = df[target].to_numpy()
    labels = sorted(np.unique(y).tolist())

    if len(labels) < 2:
        raise ValueError(
            "At least two target classes are required."
        )

    X_df = df[columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    X_df = X_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    unusable = X_df.columns[
        X_df.isna().all(axis=0)
    ].tolist()

    if unusable:
        raise ValueError(
            f"These features contain no usable numeric values: {unusable}"
        )

    X = X_df.to_numpy(dtype=float)

    class_counts = {
        str(key): int(value)
        for key, value in pd.Series(y).value_counts().items()
    }

    metrics = {
        "status": "exploratory_feasibility_evaluation",
        "dataset": "ConfiDetect posture table",
        "feature_set": set_name,
        "features": columns,
        "n_features": len(columns),
        "n_training_rows": int(len(y)),
        "class_counts": class_counts,
        "exact_duplicate_rows": int(df.duplicated().sum()),
    }

    cv_metrics = evaluate_blocked_cv(
        X,
        y,
        labels,
        cfg,
    )

    metrics.update(cv_metrics)

    final_model = make_model(cfg)
    final_model.fit(X, y)

    model_path = os.path.join(
        model_directory,
        "model.joblib",
    )

    joblib.dump(final_model, model_path)

    classifier = final_model.named_steps["clf"]

    importances = pd.Series(
        classifier.feature_importances_,
        index=columns,
        name="importance",
    ).sort_values(ascending=False)

    importances.to_csv(
        os.path.join(
            model_directory,
            "feature_importances.csv",
        ),
        header=True,
    )

    metadata = {
        "name": cfg["module_version"],
        "model_type": "RandomForestClassifier",
        "pipeline": [
            "median imputation",
            "random forest classification",
        ],
        "feature_set": set_name,
        "features": columns,
        "classes": [
            str(label)
            for label in classifier.classes_
        ],
        "output": (
            "class probabilities for Low, Neutral and Confident"
        ),
        "positive_class": "Confident",
        "trained_on": "ConfiDetect posture table",
        "n_training_rows": int(len(y)),
        "class_counts": class_counts,
        "wrap_head_tilt": cfg.get("wrap_head_tilt", True),
        "seed": cfg["seed"],
        "evaluation": {
            "method": "blocked row-level cross-validation",
            "participant_independent": False,
        },
        "intended_use": (
            "posture specialist feasibility model; "
            "not a standalone human confidence estimator"
        ),
    }

    with open(
        os.path.join(model_directory, "model_meta.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)

    with open(
        os.path.join(model_directory, "metrics.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            json_safe(metrics),
            file,
            indent=2,
            allow_nan=False,
        )

    with open(
        os.path.join(model_directory, "config_used.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            json_safe(cfg),
            file,
            indent=2,
            allow_nan=False,
        )

    card = f"""# {cfg['module_version']} model card

## Model
Random Forest classifier with {cfg['e1']['rf_trees']} trees, balanced class weights and seed {cfg['seed']}.

## Preprocessing
Median imputation fitted independently within each training fold during evaluation. The final saved model is fitted on the complete dataset.

## Training data
ConfiDetect posture table with {len(y)} rows.

Class counts:
{chr(10).join(f'- {key}: {value}' for key, value in class_counts.items())}

## Features
Feature set: {set_name}

{chr(10).join(f'- {column}' for column in columns)}

## Output
Probability estimates for Low, Neutral and Confident posture-rule classes.

## Evaluation
Method: blocked {cfg['e1']['n_blocks']}-fold row-level cross-validation.

Macro-F1: {metrics['blocked_cv_macro_f1']:.3f}

Majority-class baseline macro-F1: {metrics['majority_macro_f1']:.3f}

Evaluation unit: individual dataset rows.

Participant-independent validation: not performed because the dataset does not provide participant or recording identifiers.

## Limitations and intended use
- ConfiDetect labels are posture-rule labels, not independent human confidence ratings.
- The dataset does not provide participant or recording identifiers.
- Consecutive rows may be correlated; blocked row-level evaluation does not establish generalization to unseen participants.
- The upper_body feature set is intended for videos where the camera may not capture arms, wrists and hips.
- ConfiDetect Neutral is not equivalent to the Neutral class assigned by our human raters.
- This model is a posture specialist feasibility component, not a standalone human confidence estimator.
- Final system confidence evaluation must use our own human-labelled recordings.
"""

    with open(
        os.path.join(model_directory, "model_card.md"),
        "w",
        encoding="utf-8",
    ) as file:
        file.write(card)

    write_run_info(
        cfg,
        model_directory,
        {
            "script": "04_train_posture_model.py",
            "feature_set": set_name,
            "n_training_rows": int(len(y)),
            "evaluation_method": "blocked_row_level_cross_validation",
        },
    )

    print(json.dumps(metrics, indent=2))
    print("\nFeature importances:")
    print(importances)
    print(f"\nSaved model: {model_path}")


if __name__ == "__main__":
    main()
