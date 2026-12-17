
import argparse
import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_config, resolve, out_dir, write_run_info
from own_training import CD_COLS, CD_NAMES, bootstrap_videos

from evaluation import (
    full_report,
    majority_lopo_predictions,
    lopo_ceiling,
    single_video_classes,
    identical_window_sets,
    restrict_to_keys
)


NAMES = {
    "independent": "Independent posture model",
    "confidetect_based": "ConfiDetect-based model",
    "confidetect_raw": "ConfiDetect as published (no training on your data)",
    "majority": "Majority class"
}

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1"
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare posture models against human reviewer labels."
    )

    parser.add_argument("--exclude-ties", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--n-boot", type=int, default=1000)

    return parser.parse_args()


def boolean_values(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            default=lambda value: (
                value.item()
                if isinstance(value, np.generic)
                else str(value)
            )
        )


def save_confusion_matrices(confusions, classes, destination):
    if not confusions:
        raise ValueError("No confusion matrices are available.")

    fig, axes = plt.subplots(
        1,
        len(confusions),
        figsize=(4.2 * len(confusions), 4.2)
    )

    axes = np.atleast_1d(axes)

    try:
        for ax, (name, matrix) in zip(axes, confusions.items()):
            matrix = np.asarray(matrix)

            ax.imshow(matrix, cmap="Blues")

            ax.set_xticks(range(len(classes)))
            ax.set_yticks(range(len(classes)))

            ax.set_xticklabels(classes, fontsize=8)
            ax.set_yticklabels(classes, fontsize=8)

            ax.set_xlabel("Predicted")
            ax.set_ylabel("Reviewers' label")
            ax.set_title(name, fontsize=8)

            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(
                        j,
                        i,
                        str(matrix[i, j]),
                        ha="center",
                        va="center"
                    )

        fig.tight_layout()
        fig.savefig(destination, dpi=150)

    finally:
        plt.close(fig)


def main():
    args = parse_args()

    if args.n_boot < 0:
        raise SystemExit("--n-boot cannot be negative.")

    cfg = load_config()

    own = cfg["own"]
    classes = list(own["classes"])

    if len(classes) != 3 or len(set(classes)) != 3:
        raise SystemExit(
            "Expected exactly three unique classes in config.yaml."
        )

    if set(CD_NAMES) != set(classes):
        raise SystemExit(
            "The class names in config.yaml do not match "
            "the ConfiDetect class names."
        )

    output_dir = out_dir(cfg)
    os.makedirs(output_dir, exist_ok=True)

    suffix = f"_{args.tag}" if args.tag else ""

    # ---------------------------------------------------------
    # 1. Load human reviewer labels
    # ---------------------------------------------------------

    labels_path = resolve(cfg, own["labels_out"])

    if not os.path.isfile(labels_path):
        raise SystemExit(
            f"Human labels file not found: {labels_path}"
        )

    labels = pd.read_csv(labels_path)

    required_label_columns = [
        "participant",
        "included",
        "agreement",
        "final_label"
    ]

    missing = [
        column for column in required_label_columns
        if column not in labels.columns
    ]

    if missing:
        raise SystemExit(
            "Labels file is missing columns: "
            + ", ".join(missing)
        )

    labels = labels[boolean_values(labels["included"])].copy()

    if labels.empty:
        raise SystemExit("No included human-labelled participants found.")

    if labels["participant"].duplicated().any():
        raise SystemExit(
            "The labels file contains duplicate participant entries."
        )

    ties = labels.loc[
        labels["agreement"].astype(str).str.strip() == "all_differ",
        "participant"
    ].tolist()

    if args.exclude_ties:
        labels = labels[
            ~labels["participant"].isin(ties)
        ].copy()

    labels = labels.dropna(
        subset=["participant", "final_label"]
    )

    labels["final_label"] = (
        labels["final_label"].astype(str).str.strip()
    )

    labels = labels[
        labels["final_label"].isin(classes)
    ].copy()

    truth = dict(
        zip(labels["participant"], labels["final_label"])
    )

    parts = sorted(truth)

    if len(parts) < 2:
        raise SystemExit(
            "At least two labelled participants are required."
        )

    print("Participants included:", len(parts))
    print("Participants:", parts)
    print("Tie participants:", ties)
    print("Exclude ties:", args.exclude_ties)

    # ---------------------------------------------------------
    # 2. Load valid windows
    # ---------------------------------------------------------

    windows_path = resolve(cfg, own["windows_out"])

    if not os.path.isfile(windows_path):
        raise SystemExit(
            f"Windows file not found: {windows_path}"
        )

    base = pd.read_csv(windows_path)

    required_window_columns = [
        "participant",
        "w_start",
        "valid",
        *CD_COLS
    ]

    missing = [
        column for column in required_window_columns
        if column not in base.columns
    ]

    if missing:
        raise SystemExit(
            "Windows file is missing columns: "
            + ", ".join(missing)
        )

    base = base[
        boolean_values(base["valid"])
        & base["participant"].isin(parts)
    ].copy()

    for column in CD_COLS:
        base[column] = pd.to_numeric(
            base[column],
            errors="coerce"
        )

    cd_values = base[CD_COLS].to_numpy(dtype=float)

    usable = (
        np.isfinite(cd_values).all(axis=1)
        & (cd_values >= 0).all(axis=1)
        & (cd_values <= 1).all(axis=1)
    )

    base = base.loc[usable].copy()

    if base.empty:
        raise SystemExit(
            "No valid windows with complete ConfiDetect probabilities."
        )

    base["label"] = base["participant"].map(truth)

    # ---------------------------------------------------------
    # 3. Load trained model predictions
    # ---------------------------------------------------------

    frames = {}

    for family in ("independent", "confidetect_based"):

        prediction_path = os.path.join(
            output_dir,
            f"own_cv_predictions_windows_{family}{suffix}.csv"
        )

        if not os.path.isfile(prediction_path):
            print(
                "Missing:",
                prediction_path,
                "- run 14_train_own_model.py with matching options."
            )
            continue

        predictions = pd.read_csv(prediction_path)

        required_prediction_columns = [
            "participant",
            "w_start",
            *["p_" + name for name in classes]
        ]

        missing = [
            column for column in required_prediction_columns
            if column not in predictions.columns
        ]

        if missing:
            print(
                "Skipping",
                family,
                "- missing prediction columns:",
                ", ".join(missing)
            )
            continue

        predictions = predictions[
            predictions["participant"].isin(parts)
        ].copy()

        for column in ["p_" + name for name in classes]:
            predictions[column] = pd.to_numeric(
                predictions[column],
                errors="coerce"
            )

        probability_columns = [
            "p_" + name for name in classes
        ]

        values = predictions[probability_columns].to_numpy(
            dtype=float
        )

        valid_predictions = (
            np.isfinite(values).all(axis=1)
            & (values >= 0).all(axis=1)
            & (values <= 1).all(axis=1)
        )

        predictions = predictions.loc[
            valid_predictions
        ].copy()

        if predictions.empty:
            print("Skipping", family, "- no usable predictions.")
            continue

        frames[family] = predictions

    # ---------------------------------------------------------
    # 4. Add raw ConfiDetect predictions
    # ---------------------------------------------------------

    raw = base[
        ["participant", "w_start", "label"] + CD_COLS
    ].copy()

    frames["confidetect_raw"] = raw

    trained_families = [
        family for family in frames
        if family != "confidetect_raw"
    ]

    if not trained_families:
        raise SystemExit(
            "No trained-model predictions were found. "
            "Run 14_train_own_model.py first."
        )

    # ---------------------------------------------------------
    # 5. Find identical windows across all systems
    # ---------------------------------------------------------

    common, identity = identical_window_sets(
        {
            NAMES[family]: dataframe
            for family, dataframe in frames.items()
        }
    )

    if not common:
        raise SystemExit(
            "The systems share no identical windows. "
            "Rerun scripts 14 and 20 with matching options."
        )

    print("\nWindows available before matching:")
    print(json.dumps(identity, indent=2, default=str))

    print("\nIdentical windows used:", len(common))

    probability_columns = [
        "p_" + name for name in classes
    ]

    W = {}

    for family, dataframe in frames.items():

        result = restrict_to_keys(
            dataframe,
            common
        )

        if result.empty:
            raise SystemExit(
                f"No common windows remain for {family}."
            )

        if family == "confidetect_raw":

            raw_columns = []

            for name, source_column in zip(CD_NAMES, CD_COLS):
                destination_column = "p_" + name

                result[destination_column] = result[
                    source_column
                ]

                raw_columns.append(destination_column)

            raw_values = result[raw_columns].to_numpy(
                dtype=float
            )

            result["pred"] = [
                CD_NAMES[index]
                for index in raw_values.argmax(axis=1)
            ]

        else:
            values = result[probability_columns].to_numpy(
                dtype=float
            )

            result["pred"] = [
                classes[index]
                for index in values.argmax(axis=1)
            ]

        result["label"] = result["participant"].map(truth)

        W[family] = result

    # Check that all systems have exactly the same windows and labels.
    reference = W[next(iter(W))]

    for family, dataframe in W.items():

        if (
            dataframe["_key"].tolist()
            != reference["_key"].tolist()
        ):
            raise SystemExit(
                f"Window identity check failed for {family}."
            )

        if (
            dataframe["label"].tolist()
            != reference["label"].tolist()
        ):
            raise SystemExit(
                f"Human label consistency check failed for {family}."
            )

    # ---------------------------------------------------------
    # 6. Majority-class leave-one-participant-out baseline
    # ---------------------------------------------------------

    video_labels = [
        truth[participant]
        for participant in parts
    ]

    majority_predictions = dict(
        zip(
            parts,
            majority_lopo_predictions(
                video_labels,
                classes
            )
        )
    )

    W["majority"] = reference[
        ["participant", "w_start", "label", "_key"]
    ].copy()

    W["majority"]["pred"] = (
        W["majority"]["participant"].map(
            majority_predictions
        )
    )

    # ---------------------------------------------------------
    # 7. Aggregate predictions at video level
    # ---------------------------------------------------------

    video_results = {}

    for family, dataframe in W.items():

        if family == "majority":
            continue

        grouped = dataframe.groupby("participant")[
            probability_columns
        ].mean()

        grouped["pred"] = [
            classes[index]
            for index in grouped[
                probability_columns
            ].to_numpy().argmax(axis=1)
        ]

        video_results[family] = grouped

    video_table = pd.DataFrame({
        "participant": parts,
        "reviewers_label": video_labels,
        "majority_label": [
            majority_predictions[participant]
            for participant in parts
        ]
    })

    agreement_map = dict(
        zip(
            labels["participant"],
            labels["agreement"]
        )
    )

    video_table["agreement"] = (
        video_table["participant"].map(agreement_map)
    )

    window_counts = reference.groupby("participant").size()

    video_table["n_common_windows"] = (
        video_table["participant"].map(window_counts)
    )

    for family, grouped in video_results.items():

        renamed = grouped.rename(
            columns={
                "pred": family + "_label",
                **{
                    column: family + "_" + column
                    for column in probability_columns
                }
            }
        ).reset_index()

        video_table = video_table.merge(
            renamed,
            on="participant",
            how="left"
        )

    video_table_path = os.path.join(
        output_dir,
        f"eval_video_predictions{suffix}.csv"
    )

    video_table.to_csv(
        video_table_path,
        index=False
    )

    # ---------------------------------------------------------
    # 8. Calculate video-level and window-level metrics
    # ---------------------------------------------------------

    rows = []
    per_class_rows = []
    reports = []
    confusion_matrices = {}

    y_true = video_table["reviewers_label"].tolist()

    for family in W:

        if family == "majority":
            predictions = video_table[
                "majority_label"
            ].tolist()
        else:
            predictions = video_table[
                family + "_label"
            ].tolist()

        report = full_report(
            y_true,
            predictions,
            classes
        )

        low, high = bootstrap_videos(
            np.asarray(y_true),
            np.asarray(predictions),
            classes,
            args.n_boot,
            cfg["seed"]
        )

        rows.append({
            "level": "video",
            "system": NAMES[family],
            "n": report["n"],
            **{
                metric: round(report[metric], 4)
                for metric in METRICS
            },
            "macro_f1_ci_low": round(float(low), 4),
            "macro_f1_ci_high": round(float(high), 4)
        })

        for class_name, details in report["per_class"].items():

            per_class_rows.append({
                "level": "video",
                "system": NAMES[family],
                "class": class_name,
                **{
                    metric: (
                        details[metric]
                        if metric == "support"
                        else round(details[metric], 4)
                    )
                    for metric in details
                }
            })

        reports.append(
            f"VIDEO LEVEL: {NAMES[family]}\n"
            f"{report['report_text']}"
        )

        confusion_matrices[NAMES[family]] = (
            report["confusion_matrix"]
        )

    for family, dataframe in W.items():

        report = full_report(
            dataframe["label"].tolist(),
            dataframe["pred"].tolist(),
            classes
        )

        rows.append({
            "level": "window",
            "system": NAMES[family],
            "n": report["n"],
            **{
                metric: round(report[metric], 4)
                for metric in METRICS
            },
            "macro_f1_ci_low": np.nan,
            "macro_f1_ci_high": np.nan
        })

        for class_name, details in report["per_class"].items():

            per_class_rows.append({
                "level": "window",
                "system": NAMES[family],
                "class": class_name,
                **{
                    metric: (
                        details[metric]
                        if metric == "support"
                        else round(details[metric], 4)
                    )
                    for metric in details
                }
            })

        reports.append(
            f"WINDOW LEVEL "
            f"(identical {len(dataframe)} windows for every system): "
            f"{NAMES[family]}\n"
            f"{report['report_text']}"
        )

    summary = pd.DataFrame(rows)

    summary_path = os.path.join(
        output_dir,
        f"eval_summary{suffix}.csv"
    )

    per_class_path = os.path.join(
        output_dir,
        f"eval_per_class{suffix}.csv"
    )

    report_path = os.path.join(
        output_dir,
        f"eval_report{suffix}.txt"
    )

    summary.to_csv(summary_path, index=False)

    pd.DataFrame(per_class_rows).to_csv(
        per_class_path,
        index=False
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n\n".join(reports))

    # ---------------------------------------------------------
    # 9. Save evaluation notes
    # ---------------------------------------------------------

    notes = {
        "participants": parts,
        "tie_videos": ties,
        "ties_excluded": bool(args.exclude_ties),
        "window_identity": {
            "windows_per_system_before_matching": identity,
            "windows_used_for_every_system": len(common),
            "all_systems_scored_on_identical_windows": True
        },
        "video_counts": pd.Series(
            y_true
        ).value_counts().to_dict(),
        "highest_possible_leave_one_out_video_macro_f1": (
            lopo_ceiling(y_true, classes)
        ),
        "classes_with_one_video": (
            single_video_classes(y_true)
        ),
        "note": (
            "A class with one video cannot be predicted when that "
            "video is held out if no training examples of that class "
            "remain. Its F1 is therefore zero for that fold. "
            "Video-level metrics are the more appropriate evaluation. "
            "Window-level scores can be inflated because windows "
            "from the same video share one human label."
        )
    }

    notes_path = os.path.join(
        output_dir,
        f"eval_notes{suffix}.json"
    )

    save_json(notes_path, notes)

    # ---------------------------------------------------------
    # 10. Save video-level confusion matrices
    # ---------------------------------------------------------

    confusion_path = os.path.join(
        output_dir,
        f"eval_confusion_video{suffix}.png"
    )

    save_confusion_matrices(
        confusion_matrices,
        classes,
        confusion_path
    )

    # ---------------------------------------------------------
    # 11. Record run information
    # ---------------------------------------------------------

    write_run_info(
        cfg,
        output_dir,
        {
            "script": "20_evaluate.py",
            "exclude_ties": args.exclude_ties,
            "tag": args.tag,
            "n_boot": args.n_boot,
            "participants": parts,
            "common_windows": len(common)
        }
    )

    # ---------------------------------------------------------
    # 12. Print results
    # ---------------------------------------------------------

    print("\nEvaluation summary:")
    print(summary.to_string(index=False))

    print("\nParticipant-level predictions:")
    print(video_table.round(3).to_string(index=False))

    print("\nEvaluation notes:")
    print(json.dumps(notes, indent=2, default=str))

    print("\nSaved files:")
    print(summary_path)
    print(per_class_path)
    print(report_path)
    print(notes_path)
    print(video_table_path)
    print(confusion_path)


if __name__ == "__main__":
    main()
