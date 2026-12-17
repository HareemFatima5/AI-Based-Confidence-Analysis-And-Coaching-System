
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from common import load_config, resolve, out_dir, write_run_info
from own_training import CD_COLS
from fusion import (
    to_fusion_format,
    validate_fusion,
    recompute_check
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate and export posture model out-of-fold predictions."
    )

    parser.add_argument(
        "--family",
        default="independent",
        choices=["independent", "confidetect_based"]
    )

    parser.add_argument("--tag", default="")
    parser.add_argument("--no-recompute", action="store_true")
    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


def read_json(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Required JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Required CSV file not found: {path}")

    return pd.read_csv(path)


def valid_values(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "1.0", "yes"])
    )


def window_keys(dataframe):
    if "participant" not in dataframe.columns:
        raise ValueError("Missing participant column.")

    if "w_start" not in dataframe.columns:
        raise ValueError("Missing w_start column.")

    starts = pd.to_numeric(
        dataframe["w_start"],
        errors="coerce"
    )

    if starts.isna().any() or not np.isfinite(
        starts.to_numpy(dtype=float)
    ).all():
        raise ValueError("Invalid window start times found.")

    return (
        dataframe["participant"].astype(str)
        + "_"
        + (starts.astype(float) * 1000).round().astype(int).astype(str)
    )


def main():
    args = parse_args()

    cfg = load_config()
    own = cfg["own"]
    classes = list(own["classes"])

    output_dir = out_dir(cfg)
    os.makedirs(output_dir, exist_ok=True)

    suffix = f"_{args.tag}" if args.tag else ""

    model_directory_key = (
        "model_dir"
        if args.family == "independent"
        else "model_dir_confidetect_based"
    )

    model_directory = resolve(
        cfg,
        own[model_directory_key]
    ) + suffix

    metadata_path = os.path.join(
        model_directory,
        "model_meta.json"
    )

    metadata = read_json(metadata_path)

    required_metadata = [
        "model",
        "feature_set",
        "features"
    ]

    missing_metadata = [
        key for key in required_metadata
        if key not in metadata
    ]

    if missing_metadata:
        raise SystemExit(
            "Model metadata is missing: "
            + ", ".join(missing_metadata)
        )

    if not metadata["features"]:
        raise SystemExit("Model metadata contains no features.")

    # ---------------------------------------------------------
    # 1. Load out-of-fold predictions
    # ---------------------------------------------------------

    oof_path = os.path.join(
        output_dir,
        f"own_cv_predictions_windows_{args.family}{suffix}.csv"
    )

    oof = read_csv(oof_path)

    required_oof = [
        "participant",
        "w_start",
        *["p_" + name for name in classes]
    ]

    missing = [
        column for column in required_oof
        if column not in oof.columns
    ]

    if missing:
        raise SystemExit(
            "OOF predictions are missing columns: "
            + ", ".join(missing)
        )

    oof = oof.copy()

    oof["participant"] = oof["participant"].astype(str)

    if oof.duplicated(["participant", "w_start"]).any():
        raise SystemExit(
            "Duplicate participant/window entries found in OOF predictions."
        )

    probability_columns = [
        "p_" + name for name in classes
    ]

    for column in probability_columns:
        oof[column] = pd.to_numeric(
            oof[column],
            errors="coerce"
        )

    probabilities = oof[probability_columns].to_numpy(
        dtype=float
    )

    valid_probabilities = (
        np.isfinite(probabilities).all(axis=1)
        & (probabilities >= 0).all(axis=1)
        & (probabilities <= 1).all(axis=1)
    )

    if not valid_probabilities.all():
        raise SystemExit(
            "OOF predictions contain missing, non-finite, "
            "or out-of-range probabilities."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=0.05
    ):
        raise SystemExit(
            "OOF probabilities do not sum approximately to 1."
        )

    # ---------------------------------------------------------
    # 2. Load human labels
    # ---------------------------------------------------------

    labels = read_csv(
        resolve(cfg, own["labels_out"])
    )

    required_labels = [
        "participant",
        "final_label",
        "included"
    ]

    missing = [
        column for column in required_labels
        if column not in labels.columns
    ]

    if missing:
        raise SystemExit(
            "Human labels are missing columns: "
            + ", ".join(missing)
        )

    labels = labels[
        valid_values(labels["included"])
    ].copy()

    labels["participant"] = labels[
        "participant"
    ].astype(str)

    labels["final_label"] = (
        labels["final_label"].astype(str).str.strip()
    )

    labels = labels[
        labels["final_label"].isin(classes)
    ].copy()

    if labels["participant"].duplicated().any():
        raise SystemExit(
            "Duplicate participant labels found."
        )

    truth = dict(
        zip(
            labels["participant"],
            labels["final_label"]
        )
    )

    # ---------------------------------------------------------
    # 3. Identify included and excluded participants
    # ---------------------------------------------------------

    excluded = set(
        str(value)
        for value in metadata.get("excluded_participants", [])
    )

    included = set(oof["participant"].unique())

    missing_truth = included - set(truth)

    if missing_truth:
        raise SystemExit(
            "Some OOF participants have no valid human labels: "
            + ", ".join(sorted(missing_truth))
        )

    overlap = included.intersection(excluded)

    if overlap:
        raise SystemExit(
            "Some participants are marked both included and excluded: "
            + ", ".join(sorted(overlap))
        )

    print(
        "Participants in fusion file:",
        sorted(included)
    )

    print(
        "Participants excluded by training:",
        sorted(excluded)
    )

    # ---------------------------------------------------------
    # 4. Load original feature windows
    # ---------------------------------------------------------

    windows = read_csv(
        resolve(cfg, own["windows_out"])
    )

    required_windows = [
        "participant",
        "w_start",
        "valid",
        "video",
        *CD_COLS
    ]

    missing = [
        column for column in required_windows
        if column not in windows.columns
    ]

    if missing:
        raise SystemExit(
            "Windows file is missing columns: "
            + ", ".join(missing)
        )

    windows = windows.copy()

    windows["participant"] = (
        windows["participant"].astype(str)
    )

    windows = windows[
        windows["participant"].isin(included)
    ].copy()

    # Only valid windows are evaluated.
    evaluation_windows = windows[
        valid_values(windows["valid"])
    ].copy()

    for column in CD_COLS:
        evaluation_windows[column] = pd.to_numeric(
            evaluation_windows[column],
            errors="coerce"
        )

    cd_values = evaluation_windows[CD_COLS].to_numpy(
        dtype=float
    )

    usable = (
        np.isfinite(cd_values).all(axis=1)
        & (cd_values >= 0).all(axis=1)
        & (cd_values <= 1).all(axis=1)
    )

    evaluation_windows = evaluation_windows.loc[
        usable
    ].copy()

    evaluation_windows["label"] = (
        evaluation_windows["participant"].map(truth)
    )

    # ---------------------------------------------------------
    # 5. Merge OOF predictions with original windows
    # ---------------------------------------------------------

    windows = windows.drop(
        columns=[
            column for column in windows.columns
            if column.startswith("p_")
        ],
        errors="ignore"
    )

    windows["_k"] = window_keys(windows)

    oof["_k"] = window_keys(oof)

    if windows["_k"].duplicated().any():
        raise SystemExit(
            "Duplicate window keys found in the original windows file."
        )

    if oof["_k"].duplicated().any():
        raise SystemExit(
            "Duplicate window keys found in the OOF predictions."
        )

    parts_out = []

    for participant, group in windows.groupby(
        "participant",
        sort=True
    ):
        participant_oof = oof[
            oof["participant"] == participant
        ].copy()

        if participant_oof.empty:
            print(
                "WARNING: no OOF predictions for",
                participant
            )
            continue

        prediction_columns = [
            column for column in participant_oof.columns
            if column.startswith("p_")
        ]

        if not prediction_columns:
            raise SystemExit(
                f"No probability columns found for {participant}."
            )

        merged = group.merge(
            participant_oof[
                ["_k"] + prediction_columns
            ],
            on="_k",
            how="left",
            validate="one_to_one"
        )

        video_values = merged["video"].dropna().unique()

        if len(video_values) == 0:
            raise SystemExit(
                f"No video filename found for {participant}."
            )

        if len(video_values) > 1:
            raise SystemExit(
                f"Multiple video filenames found for {participant}."
            )

        video_id = os.path.splitext(
            os.path.basename(str(video_values[0]))
        )[0]

        formatted = to_fusion_format(
            merged,
            participant,
            video_id,
            cfg,
            truth.get(participant)
        )

        parts_out.append(formatted)

    if not parts_out:
        raise SystemExit(
            "No participant windows could be converted to fusion format."
        )

    result = pd.concat(
        parts_out,
        ignore_index=True
    )

    # ---------------------------------------------------------
    # 6. Validate fusion data
    # ---------------------------------------------------------

    checks, info = validate_fusion(
        result,
        evaluation_windows,
        oof,
        classes
    )

    report = {
        "family": args.family,
        "model": metadata["model"],
        "feature_set": metadata["feature_set"],
        "participants": sorted(included),
        "excluded_participants": sorted(excluded),
        "checks": checks,
        "info": info
    }

    # ---------------------------------------------------------
    # 7. Recompute leave-one-participant-out predictions
    # ---------------------------------------------------------

    if not args.no_recompute:

        device = "cpu"

        if not args.cpu and metadata["model"] == "xgb":
            try:
                import xgboost

                build_info = xgboost.build_info()

                if build_info.get("USE_CUDA", False):
                    device = "cuda"

            except Exception:
                device = "cpu"

        tolerance = (
            1e-6
            if metadata["model"] != "xgb"
            else 1e-3
        )

        recompute_ok, worst_difference, per_participant = (
            recompute_check(
                evaluation_windows,
                metadata["features"],
                metadata["model"],
                classes,
                cfg["seed"],
                oof,
                device,
                tolerance
            )
        )

        checks[
            "each_participant_predicted_by_a_model_that_never_saw_them"
        ] = bool(recompute_ok)

        report["recompute"] = {
            "tolerance": tolerance,
            "worst_abs_diff": worst_difference,
            "per_participant": per_participant
        }

    else:
        report["recompute"] = "skipped"

    # ---------------------------------------------------------
    # 8. Save validation report
    # ---------------------------------------------------------

    report_path = os.path.join(
        output_dir,
        f"posture_fusion_validation_{args.family}{suffix}.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            default=str
        )

    print("\nValidation results:")

    for name, passed in checks.items():
        print(
            ("PASS " if passed else "FAIL ") + name
        )

    print(
        json.dumps(
            {
                "info": info,
                "recompute": report["recompute"]
            },
            indent=2,
            default=str
        )
    )

    if not all(checks.values()):
        print(
            "\nValidation failed. "
            "The fusion CSV was NOT written."
        )
        sys.exit(1)

    # ---------------------------------------------------------
    # 9. Export validated fusion file
    # ---------------------------------------------------------

    result["source"] = "leave_one_participant_out"
    result["model_family"] = args.family

    destination = os.path.join(
        output_dir,
        f"posture_fusion_oof_{args.family}{suffix}.csv"
    )

    result.to_csv(
        destination,
        index=False
    )

    write_run_info(
        cfg,
        output_dir,
        {
            "script": "21_export_fusion.py",
            "family": args.family,
            "tag": args.tag,
            "recompute": not args.no_recompute,
            "cpu": args.cpu
        }
    )

    print("\nFusion export successful.")
    print("File:", destination)
    print("Total windows:", len(result))
    print(
        "Windows with OOF predictions:",
        info.get("windows_with_oof")
    )


if __name__ == "__main__":
    main()
