
import json
import os

import numpy as np
import pandas as pd

from common import (
    load_config,
    load_confidetect,
    out_dir,
    write_run_info,
)


def numeric_column(df, column):
    return pd.to_numeric(df[column], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )


def record(checks, name, expression, residual, tolerance, exact):
    residual = np.asarray(residual, dtype=float)
    finite = np.isfinite(residual)

    valid = residual[finite]

    if len(valid) == 0:
        mae = None
        maximum = None
        fraction = None
        holds = False
        approximate = False
    else:
        absolute = np.abs(valid)

        mae = float(np.mean(absolute))
        maximum = float(np.max(absolute))
        fraction = float(np.mean(absolute <= tolerance))

        holds = bool(fraction >= 0.999) if exact else None
        approximate = bool(fraction >= 0.9)

    checks.append({
        "identity": name,
        "expression": expression,
        "tolerance": tolerance,
        "n_valid": int(len(valid)),
        "n_missing": int(len(residual) - len(valid)),
        "mean_abs_error": mae,
        "max_abs_error": maximum,
        "share_within_tolerance": fraction,
        "holds": holds,
        "holds_approximately": approximate,
        "expected": "exact" if exact else "approximate",
    })


def safe_ratio(numerator, denominator):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)

    result = np.full(
        np.broadcast_shapes(
            numerator.shape,
            denominator.shape,
        ),
        np.nan,
        dtype=float,
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=(
            np.isfinite(denominator)
            & (np.abs(denominator) > 1e-12)
            & np.isfinite(numerator)
        ),
    )

    return result


def main():
    cfg = load_config()
    df = load_confidetect(cfg)
    output_dir = out_dir(cfg)

    required = [
        "body_lean_x",
        "shoulder_center_x",
        "hip_center_x",
        "shoulder_slope",
        "shoulder_y_diff",
        "eye_distance_ratio",
        "eye_distance",
        "shoulder_span",
        "spine_angle",
        "hip_shoulder_y_diff",
        "wrist_shoulder_ratio",
        "wrist_distance_x",
        "head_tilt_angle",
        "head_direction",
        "arm_position",
        "posture",
        cfg["target"],
    ] + cfg["numeric_columns"]

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("The ConfiDetect dataset is empty.")

    columns = [
        "body_lean_x",
        "shoulder_center_x",
        "hip_center_x",
        "shoulder_slope",
        "shoulder_y_diff",
        "eye_distance_ratio",
        "eye_distance",
        "shoulder_span",
        "spine_angle",
        "hip_shoulder_y_diff",
        "wrist_shoulder_ratio",
        "wrist_distance_x",
        "head_tilt_angle",
    ]

    values = {
        column: numeric_column(df, column)
        for column in columns
    }

    checks = []

    body_lean_expected = (
        values["shoulder_center_x"]
        - values["hip_center_x"]
    )

    record(
        checks,
        "body_lean_x",
        "shoulder_center_x - hip_center_x",
        values["body_lean_x"] - body_lean_expected,
        1e-5,
        True,
    )

    record(
        checks,
        "shoulder_slope",
        "shoulder_y_diff",
        values["shoulder_slope"] - values["shoulder_y_diff"],
        1e-5,
        True,
    )

    eye_ratio_expected = safe_ratio(
        values["eye_distance"],
        values["shoulder_span"],
    )

    record(
        checks,
        "eye_distance_ratio",
        "eye_distance / shoulder_span",
        values["eye_distance_ratio"] - eye_ratio_expected,
        1e-5,
        True,
    )

    spine_prediction = (
        90.0
        + np.degrees(
            np.arctan2(
                values["body_lean_x"],
                values["hip_shoulder_y_diff"],
            )
        )
    )

    record(
        checks,
        "spine_angle",
        "90 + degrees(atan2(body_lean_x, hip_shoulder_y_diff))",
        values["spine_angle"] - spine_prediction,
        0.05,
        True,
    )

    wrist_ratio_expected = safe_ratio(
        values["wrist_distance_x"],
        values["shoulder_span"],
    )

    record(
        checks,
        "wrist_shoulder_ratio",
        "wrist_distance_x / shoulder_span",
        values["wrist_shoulder_ratio"] - wrist_ratio_expected,
        0.02,
        False,
    )

    result = pd.DataFrame(checks)

    result.to_csv(
        os.path.join(
            output_dir,
            "confidetect_definition_checks.csv",
        ),
        index=False,
    )

    tilt = values["head_tilt_angle"]

    above_90 = tilt.abs() > 90
    below_or_equal_90 = tilt.abs() <= 90

    tilt_summary = {
        "n_valid_head_tilt": int(tilt.notna().sum()),
        "n_missing_head_tilt": int(tilt.isna().sum()),
        "share_abs_above_90": (
            float(above_90.mean())
            if len(tilt) > 0
            else None
        ),
        "head_direction_for_abs_above_90": {
            str(key): int(value)
            for key, value in df.loc[
                above_90.fillna(False),
                "head_direction",
            ].value_counts().items()
        },
        "head_direction_for_abs_below_or_equal_90": {
            str(key): int(value)
            for key, value in df.loc[
                below_or_equal_90.fillna(False),
                "head_direction",
            ].value_counts().items()
        },
    }

    with open(
        os.path.join(
            output_dir,
            "confidetect_head_tilt_check.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(tilt_summary, file, indent=2, allow_nan=False)

    frames = []

    grouping_columns = [
        "head_direction",
        "arm_position",
        "posture",
        cfg["target"],
    ]

    numeric_data = df[cfg["numeric_columns"]].apply(
        pd.to_numeric,
        errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)

    for column in grouping_columns:
        temporary = numeric_data.copy()
        temporary[column] = df[column].values

        grouped = temporary.groupby(
            column,
            dropna=False,
        )[cfg["numeric_columns"]].agg(["min", "max"])

        grouped.columns = [
            f"{feature}_{statistic}"
            for feature, statistic in grouped.columns
        ]

        grouped = grouped.reset_index().rename(
            columns={column: "level"}
        )

        grouped.insert(0, "column", column)
        frames.append(grouped)

    rule_ranges = pd.concat(
        frames,
        ignore_index=True,
    )

    rule_ranges.to_csv(
        os.path.join(
            output_dir,
            "confidetect_label_rule_ranges.csv",
        ),
        index=False,
    )

    write_run_info(
        cfg,
        output_dir,
        {"script": "02_definition_checks.py"},
    )

    print("Definition checks:")
    print(result.to_string(index=False))

    print("\nHead tilt check:")
    print(json.dumps(tilt_summary, indent=2, allow_nan=False))

    print("\nSaved outputs:")
    print(output_dir)


if __name__ == "__main__":
    main()
