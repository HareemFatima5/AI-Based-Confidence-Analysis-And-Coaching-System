
import argparse
import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import load_config, resolve, out_dir, write_run_info
from own_training import confidetect_baseline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate ConfiDetect predictions against human video labels."
    )

    parser.add_argument("--windows", default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--write-pseudo", action="store_true")

    return parser.parse_args()


def save_confusion_matrix(cm, classes, destination):
    matrix = np.asarray(cm)

    if matrix.shape != (len(classes), len(classes)):
        raise ValueError(
            f"Unexpected confusion matrix shape: {matrix.shape}"
        )

    fig, ax = plt.subplots(figsize=(5, 4.5))

    try:
        ax.imshow(matrix, cmap="Blues")

        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))

        ax.set_xticklabels(classes, rotation=20)
        ax.set_yticklabels(classes)

        ax.set_xlabel("ConfiDetect predicted label")
        ax.set_ylabel("Human reviewer label")

        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center"
                )

        ax.set_title("ConfiDetect baseline confusion matrix")

        fig.tight_layout()
        fig.savefig(destination, dpi=150)

    finally:
        plt.close(fig)


def main():
    args = parse_args()

    if args.n_boot < 0:
        raise SystemExit("--n-boot cannot be negative.")

    cfg = load_config()

    classes = list(cfg["own"]["classes"])

    required = [
        "participant",
        "valid",
        "label",
        "cd_p_low",
        "cd_p_neutral",
        "cd_p_confident"
    ]

    source = args.windows or resolve(
        cfg,
        cfg["own"]["windows_out"]
    )

    if not os.path.isfile(source):
        raise SystemExit(f"Windows file not found: {source}")

    full = pd.read_csv(source)

    missing = [
        column for column in required
        if column not in full.columns
    ]

    if missing:
        raise SystemExit(
            "Windows file is missing required columns: "
            + ", ".join(missing)
        )

    if len(classes) != 3:
        raise SystemExit(
            "This script expects exactly three classes: "
            "Low, Neutral, Confident."
        )

    if full.empty:
        raise SystemExit("Windows file contains no rows.")

    # Convert valid values safely.
    valid = (
        full["valid"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )

    df = full.loc[valid].copy()

    if df.empty:
        raise SystemExit("No valid windows found.")

    probability_columns = [
        "cd_p_low",
        "cd_p_neutral",
        "cd_p_confident"
    ]

    for column in probability_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Keep windows with complete, finite ConfiDetect probabilities.
    probability_values = df[probability_columns].to_numpy(
        dtype=float
    )

    usable = (
        np.isfinite(probability_values).all(axis=1)
        & (probability_values >= 0).all(axis=1)
        & (probability_values <= 1).all(axis=1)
    )

    df = df.loc[usable].copy()

    if df.empty:
        raise SystemExit(
            "No valid windows have complete, finite ConfiDetect probabilities."
        )

    # The baseline requires human labels for comparison.
    df["label"] = df["label"].astype(str).str.strip()

    df = df[
        df["label"].isin(classes)
        & df["participant"].notna()
    ].copy()

    if df.empty:
        raise SystemExit(
            "No windows remain with valid human labels and participant IDs."
        )

    # Check probability sums.
    probability_values = df[probability_columns].to_numpy(
        dtype=float
    )

    probability_sums = probability_values.sum(axis=1)

    if not np.allclose(
        probability_sums,
        1.0,
        atol=0.05
    ):
        raise SystemExit(
            "ConfiDetect probabilities do not sum approximately to 1. "
            "Check the saved model predictions."
        )

    print("Valid windows used:", len(df))
    print("Participants used:", df["participant"].nunique())
    print("Human label distribution:")
    print(df.groupby("participant")["label"].first().value_counts())

    # Evaluate the baseline against human video labels.
    result, video_table, confusion = confidetect_baseline(
        df,
        classes,
        args.n_boot,
        cfg["seed"]
    )

    if video_table.empty:
        raise SystemExit(
            "No participant-level predictions could be generated."
        )

    output_dir = out_dir(cfg)

    os.makedirs(output_dir, exist_ok=True)

    table_path = os.path.join(
        output_dir,
        "own_confidetect_baseline_videos.csv"
    )

    json_path = os.path.join(
        output_dir,
        "own_confidetect_baseline.json"
    )

    matrix_path = os.path.join(
        output_dir,
        "own_confidetect_baseline_confusion.png"
    )

    video_table.round(4).to_csv(
        table_path,
        index=False
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=2,
            default=lambda value: (
                value.item()
                if isinstance(value, np.generic)
                else str(value)
            )
        )

    save_confusion_matrix(
        confusion,
        classes,
        matrix_path
    )

    print("\nParticipant-level results:")
    print(video_table.round(3).to_string(index=False))

    print("\nBaseline metrics:")
    print(json.dumps(result, indent=2, default=str))

    print("\nSaved:")
    print(table_path)
    print(json_path)
    print(matrix_path)

    # Optional pseudo-label export.
    # This does not replace the original human labels.
    if args.write_pseudo:
        if "participant" not in video_table.columns:
            raise SystemExit(
                "Cannot generate pseudo-labels: participant column missing."
            )

        if "cd_label" not in video_table.columns:
            raise SystemExit(
                "Cannot generate pseudo-labels: cd_label column missing."
            )

        participant_predictions = (
            video_table
            .dropna(subset=["participant", "cd_label"])
            .drop_duplicates(subset=["participant"])
            .set_index("participant")["cd_label"]
        )

        pseudo = full.copy()

        # Preserve the original reviewer label.
        pseudo["human_label"] = pseudo["label"]

        pseudo["label"] = pseudo["participant"].map(
            participant_predictions
        )

        pseudo = pseudo.dropna(subset=["label"])

        pseudo_path = os.path.join(
            output_dir,
            "own_windows_cdlabels.csv"
        )

        pseudo.to_csv(
            pseudo_path,
            index=False
        )

        print("\nPseudo-label file written:")
        print(pseudo_path)

        print(
            "WARNING: These are ConfiDetect-generated labels, "
            "not human reviewer labels."
        )

    write_run_info(
        cfg,
        output_dir,
        {
            "script": "19_confidetect_baseline.py",
            "source": source,
            "n_boot": args.n_boot,
            "write_pseudo": args.write_pseudo
        }
    )


if __name__ == "__main__":
    main()
