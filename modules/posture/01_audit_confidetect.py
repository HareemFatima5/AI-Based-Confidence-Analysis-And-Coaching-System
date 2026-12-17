
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (
    load_config,
    load_confidetect,
    prepare_dataset,
    out_dir,
    write_run_info,
)


def main():
    cfg = load_config()
    raw = load_confidetect(cfg)
    df = prepare_dataset(cfg, raw)
    output_dir = out_dir(cfg)

    numeric_columns = cfg["numeric_columns"]
    target = cfg["target"]
    categorical_columns = list(cfg["categorical_columns"])

    required_columns = list(dict.fromkeys(
        numeric_columns + categorical_columns + [target]
    ))

    missing_columns = [
        column for column in required_columns
        if column not in raw.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    if raw.empty:
        raise ValueError("The ConfiDetect dataset is empty.")

    if len(numeric_columns) == 0:
        raise ValueError("No numeric columns are configured.")

    if len(numeric_columns) > 16:
        raise ValueError(
            "The histogram layout supports at most 16 numeric features."
        )

    numeric_raw = raw[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    numeric_wrapped = df[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    class_counts = raw[target].value_counts(dropna=False)
    class_shares = raw[target].value_counts(
        normalize=True, dropna=False
    )

    categorical_levels = {}

    for column in categorical_columns + [target]:
        categorical_levels[column] = {
            str(key): int(value)
            for key, value in raw[column].value_counts(
                dropna=False
            ).items()
        }

    report = {
        "n_rows": int(len(raw)),
        "n_columns": int(raw.shape[1]),
        "missing_total": int(raw.isna().sum().sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
        "class_counts": {
            str(key): int(value)
            for key, value in class_counts.items()
        },
        "class_share": {
            str(key): float(value)
            for key, value in class_shares.items()
        },
        "categorical_levels": categorical_levels,
        "numeric_missing_after_conversion": {
            column: int(numeric_raw[column].isna().sum())
            for column in numeric_columns
        },
        "numeric_non_finite": {
            column: int(
                (~np.isfinite(numeric_raw[column].dropna())).sum()
            )
            for column in numeric_columns
        },
    }

    with open(
        os.path.join(output_dir, "confidetect_audit.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2, allow_nan=False)

    ranges = numeric_raw.describe().T[
        ["min", "max", "mean", "std"]
    ]
    ranges.to_csv(
        os.path.join(output_dir, "confidetect_ranges.csv")
    )

    ranges_wrapped = numeric_wrapped.describe().T[
        ["min", "max", "mean", "std"]
    ]
    ranges_wrapped.to_csv(
        os.path.join(output_dir, "confidetect_ranges_wrapped.csv")
    )

    analysis_df = df.copy()

    for column in numeric_columns:
        analysis_df[column] = pd.to_numeric(
            analysis_df[column], errors="coerce"
        )

    by_class = analysis_df.groupby(
        target, dropna=False
    )[numeric_columns].mean().T

    by_class.to_csv(
        os.path.join(
            output_dir,
            "confidetect_feature_means_by_class.csv",
        )
    )

    run_lengths = (
        raw[target] != raw[target].shift()
    ).cumsum()

    runs = raw.groupby(run_lengths)[target].agg(
        ["first", "size"]
    )
    runs.columns = ["label", "length"]

    runs.to_csv(
        os.path.join(
            output_dir,
            "confidetect_label_runs.csv",
        ),
        index=False,
    )

    lag1 = {}

    for column in numeric_columns:
        series = numeric_raw[column]

        if series.notna().sum() < 2:
            lag1[column] = None
        else:
            value = series.autocorr(lag=1)
            lag1[column] = (
                float(value) if np.isfinite(value) else None
            )

    pd.Series(
        lag1,
        name="lag1_autocorr",
    ).to_csv(
        os.path.join(
            output_dir,
            "confidetect_lag1_autocorr.csv",
        )
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    raw[target].value_counts(dropna=False).plot(
        kind="bar", ax=ax
    )

    ax.set_title("ConfiDetect Class Distribution")
    ax.set_ylabel("Rows")
    ax.set_xlabel("Confidence Label")

    fig.tight_layout()
    fig.savefig(
        os.path.join(
            output_dir,
            "confidetect_class_counts.png",
        ),
        dpi=150,
    )
    plt.close(fig)

    n_features = len(numeric_columns)
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 4 * n_rows),
        squeeze=False,
    )

    for ax, column in zip(axes.ravel(), numeric_columns):
        for label, group in analysis_df.groupby(
            target, dropna=False
        ):
            values = group[column].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            if len(values) > 0:
                ax.hist(
                    values,
                    bins=40,
                    alpha=0.5,
                    label=str(label),
                )

        ax.set_title(column, fontsize=9)
        ax.set_ylabel("Frequency")

    axes.ravel()[0].legend(fontsize=8)

    for ax in axes.ravel()[n_features:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(
        os.path.join(
            output_dir,
            "confidetect_feature_histograms.png",
        ),
        dpi=120,
    )
    plt.close(fig)

    correlation_data = numeric_wrapped.replace(
        [np.inf, -np.inf], np.nan
    )

    corr = correlation_data.corr()

    corr.to_csv(
        os.path.join(
            output_dir,
            "confidetect_feature_correlations.csv",
        )
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(
        corr.values,
        vmin=-1,
        vmax=1,
        cmap="coolwarm",
        aspect="auto",
    )

    ax.set_xticks(range(len(numeric_columns)))
    ax.set_yticks(range(len(numeric_columns)))

    ax.set_xticklabels(
        numeric_columns,
        rotation=90,
        fontsize=7,
    )
    ax.set_yticklabels(
        numeric_columns,
        fontsize=7,
    )

    ax.set_title("ConfiDetect Feature Correlations")
    fig.colorbar(im, ax=ax)

    fig.tight_layout()
    fig.savefig(
        os.path.join(
            output_dir,
            "confidetect_feature_correlations.png",
        ),
        dpi=150,
    )
    plt.close(fig)

    write_run_info(
        cfg,
        output_dir,
        {"script": "01_audit_confidetect.py"},
    )

    print(json.dumps(report, indent=2, allow_nan=False))
    print("\nLabel run lengths:")
    print(runs.groupby("label", dropna=False)["length"].describe())


if __name__ == "__main__":
    main()
