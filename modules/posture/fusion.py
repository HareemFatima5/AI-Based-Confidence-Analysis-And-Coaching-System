
import numpy as np
import pandas as pd

from window_features import all_feature_names


FUSION_CLASSES = ["Low", "Neutral", "Confident"]


def to_fusion_format(
    tl,
    participant_id,
    video_id,
    cfg,
    human_label=None
):
    required = ["w_start", "w_end", "valid"]

    missing = [c for c in required if c not in tl.columns]
    if missing:
        raise ValueError(
            f"Timeline is missing required columns: {missing}"
        )

    out = pd.DataFrame({
        "participant_id": participant_id,
        "video_id": video_id,
        "window_start_s": tl["w_start"].to_numpy(),
        "window_end_s": tl["w_end"].to_numpy(),
        "valid": tl["valid"].fillna(False).astype(bool).to_numpy()
    })

    for feature in all_feature_names(cfg):
        if feature in tl.columns:
            out[feature] = tl[feature].to_numpy()
        else:
            out[feature] = np.nan

    probabilities = {}

    for class_name in FUSION_CLASSES:
        column = "p_" + class_name

        if column in tl.columns:
            probabilities[class_name] = pd.to_numeric(
                tl[column],
                errors="coerce"
            ).to_numpy(dtype=float)
        else:
            probabilities[class_name] = np.full(
                len(tl),
                np.nan,
                dtype=float
            )

        out["prob_" + class_name.lower()] = probabilities[class_name]

    probability_matrix = np.column_stack([
        probabilities[c] for c in FUSION_CLASSES
    ])

    valid_rows = (
        np.isfinite(probability_matrix).all(axis=1)
        & out["valid"].to_numpy(dtype=bool)
    )

    predicted = np.full(len(tl), None, dtype=object)

    if valid_rows.any():
        predicted[valid_rows] = [
            FUSION_CLASSES[index]
            for index in probability_matrix[valid_rows].argmax(axis=1)
        ]

    out["predicted_class"] = predicted

    if human_label is not None:
        if np.isscalar(human_label):
            out["human_label"] = human_label
        else:
            if len(human_label) != len(out):
                raise ValueError(
                    "human_label must have the same number of values as timeline rows."
                )

            out["human_label"] = list(human_label)

    leading_columns = [
        "participant_id",
        "video_id",
        "window_start_s",
        "window_end_s",
        "valid",
        "predicted_class",
        "prob_low",
        "prob_neutral",
        "prob_confident"
    ]

    remaining_columns = [
        c for c in out.columns
        if c not in leading_columns
    ]

    return out[leading_columns + remaining_columns]


def _keys(df, participant_column, start_column):
    required = [participant_column, start_column]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Cannot construct window keys. Missing columns: {missing}"
        )

    starts = pd.to_numeric(
        df[start_column],
        errors="coerce"
    )

    if starts.isna().any():
        raise ValueError(
            f"Column '{start_column}' contains missing or invalid window times."
        )

    return set(zip(
        df[participant_column].astype(str),
        (starts * 1000).round().astype(int)
    ))


def validate_fusion(
    res,
    eval_windows,
    oof,
    classes=None,
    tol=1e-6
):
    classes = list(classes or FUSION_CLASSES)

    if len(classes) != len(set(classes)):
        raise ValueError("Class names must be unique.")

    required_res = [
        "participant_id",
        "window_start_s",
        "valid",
        "predicted_class"
    ]

    required_eval = [
        "participant",
        "w_start"
    ]

    required_oof = [
        "participant",
        "w_start"
    ] + ["p_" + c for c in classes]

    for name, df, required in (
        ("fusion result", res, required_res),
        ("evaluation windows", eval_windows, required_eval),
        ("OOF predictions", oof, required_oof)
    ):
        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(
                f"{name} is missing required columns: {missing}"
            )

    probability_columns = [
        "prob_" + c.lower()
        for c in classes
    ]

    missing_probabilities = [
        c for c in probability_columns
        if c not in res.columns
    ]

    if missing_probabilities:
        raise ValueError(
            "Fusion result is missing probability columns: "
            f"{missing_probabilities}"
        )

    checks = {}

    result_keys = _keys(
        res,
        "participant_id",
        "window_start_s"
    )

    eval_keys = _keys(
        eval_windows,
        "participant",
        "w_start"
    )

    oof_keys = _keys(
        oof,
        "participant",
        "w_start"
    )

    checks["row_keys_unique"] = len(result_keys) == len(res)

    checks["evaluation_keys_unique"] = (
        len(eval_keys) == len(eval_windows)
    )

    checks["oof_keys_unique"] = len(oof_keys) == len(oof)

    checks["every_oof_window_exists_in_dataset"] = (
        oof_keys.issubset(result_keys)
    )

    checks["every_evaluation_window_has_oof"] = (
        eval_keys.issubset(oof_keys)
    )

    checks["oof_covers_only_evaluation_windows"] = (
        oof_keys.issubset(eval_keys)
    )

    probability_matrix = res[probability_columns].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    has_probabilities = np.isfinite(probability_matrix).all(axis=1)

    checks["rows_with_probabilities_equal_oof_rows"] = (
        int(has_probabilities.sum()) == len(oof)
    )

    valid_rows = res["valid"].fillna(False).astype(bool).to_numpy()

    checks["invalid_rows_have_no_prediction"] = bool(
        res.loc[~valid_rows, "predicted_class"].isna().all()
    )

    probability_rows = probability_matrix[has_probabilities]

    if len(probability_rows):
        probability_sums = probability_rows.sum(axis=1)

        checks["probabilities_sum_to_one"] = bool(
            np.allclose(
                probability_sums,
                1.0,
                atol=1e-4
            )
        )

        checks["probabilities_in_range"] = bool(
            (
                (probability_rows >= -1e-9)
                & (probability_rows <= 1 + 1e-9)
            ).all()
        )

        expected_predictions = np.asarray(
            classes,
            dtype=object
        )[probability_rows.argmax(axis=1)]

        actual_predictions = (
            res.loc[has_probabilities, "predicted_class"]
            .to_numpy()
        )

        checks["predicted_class_is_argmax"] = bool(
            np.array_equal(
                actual_predictions,
                expected_predictions
            )
        )

    else:
        checks["probabilities_sum_to_one"] = False
        checks["probabilities_in_range"] = False
        checks["predicted_class_is_argmax"] = False

    checks["rows_without_probabilities_have_no_prediction"] = bool(
        res.loc[~has_probabilities, "predicted_class"].isna().all()
    )

    result_with_probs = res.loc[has_probabilities].copy()

    result_with_probs["_key"] = list(zip(
        result_with_probs["participant_id"].astype(str),
        (
            pd.to_numeric(
                result_with_probs["window_start_s"],
                errors="coerce"
            ) * 1000
        ).round().astype(int)
    ))

    oof_copy = oof.copy()

    oof_copy["_key"] = list(zip(
        oof_copy["participant"].astype(str),
        (
            pd.to_numeric(
                oof_copy["w_start"],
                errors="coerce"
            ) * 1000
        ).round().astype(int)
    ))

    joined = result_with_probs.merge(
        oof_copy,
        on="_key",
        how="inner",
        suffixes=("_fusion", "_oof")
    )

    differences = []

    for class_name, probability_column in zip(
        classes,
        probability_columns
    ):
        left = pd.to_numeric(
            joined[probability_column],
            errors="coerce"
        ).to_numpy(dtype=float)

        right = pd.to_numeric(
            joined["p_" + class_name],
            errors="coerce"
        ).to_numpy(dtype=float)

        differences.append(np.abs(left - right))

    if len(joined) and differences:
        max_difference = float(
            np.max(np.concatenate(differences))
        )
    else:
        max_difference = float("nan")

    checks["probabilities_equal_oof_source"] = bool(
        len(joined) == len(oof)
        and np.isfinite(max_difference)
        and max_difference <= tol
    )

    if "human_label" in res.columns:
        checks["one_label_per_participant"] = bool(
            (
                res.groupby("participant_id")["human_label"]
                .nunique(dropna=True)
                <= 1
            ).all()
        )

    details = {
        "windows_in_dataset": int(len(res)),
        "windows_with_oof": int(has_probabilities.sum()),
        "max_abs_diff_vs_oof": max_difference
    }

    return checks, details


def recompute_check(
    df_eval,
    features,
    model_name,
    classes,
    seed,
    oof,
    device="cpu",
    tol=1e-6
):
    from own_training import leave_one_participant_out

    classes = list(classes)

    required_oof = [
        "participant",
        "w_start"
    ] + ["p_" + c for c in classes]

    missing = [
        c for c in required_oof
        if c not in oof.columns
    ]

    if missing:
        raise ValueError(
            f"OOF data is missing required columns: {missing}"
        )

    again = leave_one_participant_out(
        df_eval,
        features,
        model_name,
        classes,
        seed,
        device
    )

    if again is None or again.empty:
        return False, float("nan"), {}

    required_again = [
        "participant",
        "w_start"
    ] + ["p_" + c for c in classes]

    missing = [
        c for c in required_again
        if c not in again.columns
    ]

    if missing:
        raise ValueError(
            f"Recomputed OOF data is missing columns: {missing}"
        )

    a = again[required_again].copy()
    b = oof[required_oof].copy()

    a["_key"] = list(zip(
        a["participant"].astype(str),
        (
            pd.to_numeric(a["w_start"], errors="coerce") * 1000
        ).round().astype(int)
    ))

    b["_key"] = list(zip(
        b["participant"].astype(str),
        (
            pd.to_numeric(b["w_start"], errors="coerce") * 1000
        ).round().astype(int)
    ))

    if a["_key"].duplicated().any() or b["_key"].duplicated().any():
        return False, float("nan"), {}

    if set(a["_key"]) != set(b["_key"]):
        return False, float("nan"), {}

    joined = a.merge(
        b,
        on="_key",
        how="inner",
        suffixes=("_new", "_old")
    )

    if len(joined) != len(a) or len(joined) != len(b):
        return False, float("nan"), {}

    per_participant = {}

    for participant, group in joined.groupby("participant_new"):
        differences = []

        for class_name in classes:
            new_values = pd.to_numeric(
                group["p_" + class_name + "_new"],
                errors="coerce"
            ).to_numpy(dtype=float)

            old_values = pd.to_numeric(
                group["p_" + class_name + "_old"],
                errors="coerce"
            ).to_numpy(dtype=float)

            if (
                not np.isfinite(new_values).all()
                or not np.isfinite(old_values).all()
            ):
                return False, float("nan"), per_participant

            differences.append(
                np.abs(new_values - old_values)
            )

        per_participant[str(participant)] = float(
            np.max(np.concatenate(differences))
        )

    worst_difference = (
        max(per_participant.values())
        if per_participant
        else float("nan")
    )

    passed = bool(
        np.isfinite(worst_difference)
        and worst_difference <= tol
    )

    return passed, worst_difference, per_participant
