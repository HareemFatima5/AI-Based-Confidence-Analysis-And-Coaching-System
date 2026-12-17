
import itertools
from collections import Counter

import numpy as np

from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


def full_report(y_true, y_pred, classes):
    y_true = list(y_true)
    y_pred = list(y_pred)
    classes = list(classes)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have the same length."
        )

    if not classes:
        raise ValueError("At least one class must be provided.")

    if len(set(classes)) != len(classes):
        raise ValueError("Class names must be unique.")

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    unknown_true = set(y_true) - set(classes)
    unknown_pred = set(y_pred) - set(classes)

    if unknown_true or unknown_pred:
        raise ValueError(
            f"Unknown labels found. "
            f"True: {unknown_true}, predicted: {unknown_pred}"
        )

    present = [
        c for c in classes
        if c in set(y_true)
    ]

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=classes,
            zero_division=0
        )
    )

    per_class = {
        c: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i])
        }
        for i, c in enumerate(classes)
    }

    indices = [
        classes.index(c)
        for c in present
    ]

    present_support = np.asarray(
        [support[i] for i in indices],
        dtype=float
    )

    weighted_f1 = (
        float(
            np.sum(
                [
                    f1[i] * support[i]
                    for i in indices
                ]
            ) / present_support.sum()
        )
        if present_support.sum() > 0
        else 0.0
    )

    return {
        "n": len(y_true),

        "accuracy": float(
            np.mean([
                actual == predicted
                for actual, predicted in zip(y_true, y_pred)
            ])
        ),

        "balanced_accuracy": float(
            np.mean([recall[i] for i in indices])
        ),

        "macro_precision": float(
            np.mean([precision[i] for i in indices])
        ),

        "macro_recall": float(
            np.mean([recall[i] for i in indices])
        ),

        "macro_f1": float(
            np.mean([f1[i] for i in indices])
        ),

        "weighted_f1": weighted_f1,

        "per_class": per_class,

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=classes
        ).tolist(),

        "report_text": classification_report(
            y_true,
            y_pred,
            labels=classes,
            zero_division=0
        )
    }


def majority_lopo_predictions(labels, classes):
    labels = list(labels)
    classes = list(classes)

    if len(set(labels) - set(classes)) > 0:
        raise ValueError(
            "Labels contain classes not listed in classes."
        )

    if len(labels) < 2:
        raise ValueError(
            "At least two videos are required for LOPO majority predictions."
        )

    if not classes:
        raise ValueError("At least one class must be provided.")

    output = []

    for i in range(len(labels)):
        remaining = labels[:i] + labels[i + 1:]

        counts = Counter(remaining)

        highest_count = max(counts.values())

        prediction = next(
            c for c in classes
            if counts.get(c, 0) == highest_count
        )

        output.append(prediction)

    return output


def _macro_f1_fast(y_true, y_pred, present):
    if not present:
        return 0.0

    total = 0.0

    for class_name in present:
        tp = 0
        fp = 0
        fn = 0

        for actual, predicted in zip(y_true, y_pred):

            if predicted == class_name:
                if actual == class_name:
                    tp += 1
                else:
                    fp += 1

            elif actual == class_name:
                fn += 1

        denominator = 2 * tp + fp + fn

        score = (
            2 * tp / denominator
            if denominator > 0
            else 0.0
        )

        total += score

    return total / len(present)


def lopo_ceiling(labels, classes, max_combos=300000):
    labels = list(labels)
    classes = list(classes)

    if not labels:
        return None

    if not classes:
        return None

    if max_combos < 1:
        raise ValueError("max_combos must be positive.")

    if set(labels) - set(classes):
        raise ValueError(
            "Labels contain classes not listed in classes."
        )

    present = [
        c for c in classes
        if c in set(labels)
    ]

    allowed = []

    for i in range(len(labels)):
        remaining = labels[:i] + labels[i + 1:]

        possible = sorted(set(remaining))

        if not possible:
            return None

        allowed.append(possible)

    combinations = 1

    for possibilities in allowed:
        combinations *= len(possibilities)

        if combinations > max_combos:
            return None

    best = 0.0

    for combination in itertools.product(*allowed):
        score = _macro_f1_fast(
            labels,
            combination,
            present
        )

        if score > best:
            best = score

    return float(best)


def single_video_classes(labels):
    counts = Counter(labels)

    return sorted(
        class_name
        for class_name, count in counts.items()
        if count == 1
    )


def window_key(
    df,
    participant_col="participant",
    start_col="w_start"
):
    required = [
        participant_col,
        start_col
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing window-key columns: {missing}"
        )

    participants = df[participant_col].astype(str)

    starts = df[start_col].to_numpy(dtype=float)

    if not np.isfinite(starts).all():
        raise ValueError(
            "Window start times contain missing or non-finite values."
        )

    milliseconds = np.rint(
        starts * 1000
    ).astype(np.int64)

    return list(
        zip(
            participants,
            milliseconds
        )
    )


def identical_window_sets(frames):
    if not frames:
        return set(), {}

    keys = {
        name: set(window_key(frame))
        for name, frame in frames.items()
    }

    common = set.intersection(
        *keys.values()
    )

    info = {
        name: {
            "windows_before": len(key_set),
            "windows_in_common": len(common)
        }
        for name, key_set in keys.items()
    }

    return common, info


def restrict_to_keys(df, keys):
    keys = set(keys)

    current_keys = window_key(df)

    mask = np.asarray(
        [
            key in keys
            for key in current_keys
        ],
        dtype=bool
    )

    output = df.loc[mask].copy()

    output["_key"] = [
        key
        for key, keep in zip(current_keys, mask)
        if keep
    ]

    output = (
        output.sort_values("_key")
        .reset_index(drop=True)
    )

    return output
