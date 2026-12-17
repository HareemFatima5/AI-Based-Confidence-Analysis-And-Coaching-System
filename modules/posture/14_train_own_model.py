
import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from common import load_config, resolve, out_dir, write_run_info
from own_training import (
    feature_sets,
    available_models,
    evaluate_config,
    make_model,
    CD_COLS
)
from evaluation import lopo_ceiling, single_video_classes


FAMILIES = {
    "independent": {
        "set": "base",
        "dir_key": "model_dir",
        "meaning": "posture and head-movement features only, without ConfiDetect input"
    },
    "confidetect_based": {
        "set": "base_plus_confidetect",
        "dir_key": "model_dir_confidetect_based",
        "meaning": "posture and head-movement features plus ConfiDetect probabilities"
    }
}


def choose_device(force_cpu):
    if force_cpu:
        return "cpu"

    try:
        import xgboost

        info = xgboost.build_info()

        if info.get("USE_CUDA", False):
            return "cuda"

    except Exception:
        pass

    return "cpu"


def load_windows(path):
    df = pd.read_csv(path)

    required = [
        "participant",
        "label",
        "w_start",
        "valid"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Windows CSV is missing required columns: {missing}"
        )

    valid_values = (
        df["valid"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df = df[
        valid_values.isin(["true", "1", "yes"])
    ].copy()

    df["label"] = df["label"].astype(str).str.strip()
    df["participant"] = df["participant"].astype(str).str.strip()

    df = df[
        df["participant"].ne("")
        & df["label"].ne("")
        & df["label"].ne("nan")
    ].copy()

    return df


def exclude_tie_participants(df, cfg):
    labels_path = resolve(cfg, cfg["own"]["labels_out"])

    if not os.path.exists(labels_path):
        raise FileNotFoundError(
            f"Could not find labels file: {labels_path}"
        )

    labels = pd.read_csv(labels_path)

    required = ["participant", "agreement"]

    missing = [
        col for col in required
        if col not in labels.columns
    ]

    if missing:
        raise ValueError(
            f"Labels CSV is missing columns: {missing}"
        )

    excluded = labels.loc[
        labels["agreement"].astype(str).str.strip().eq("all_differ"),
        "participant"
    ].astype(str).tolist()

    df = df[
        ~df["participant"].isin(excluded)
    ].copy()

    return df, excluded


def validate_labels(df, classes):
    if df.empty:
        raise ValueError("No valid labelled windows remain.")

    unexpected = sorted(
        set(df["label"].dropna().unique()) - set(classes)
    )

    if unexpected:
        raise ValueError(
            f"Unexpected labels found: {unexpected}. "
            f"Expected only: {classes}"
        )

    label_counts = (
        df.groupby("participant")["label"]
        .nunique()
    )

    if (label_counts > 1).any():
        bad = label_counts[label_counts > 1].index.tolist()

        raise ValueError(
            f"Participants have inconsistent labels: {bad}"
        )

    if df["label"].nunique() < 2:
        raise ValueError(
            "At least two different classes are required for training."
        )


def describe_dataset(df, classes):
    videos = (
        df.groupby("participant")["label"]
        .first()
    )

    counts = videos.value_counts().to_dict()

    ceiling = lopo_ceiling(
        videos.tolist(),
        classes
    )

    one_video_classes = single_video_classes(
        videos.tolist()
    )

    return videos, counts, ceiling, one_video_classes


def save_confusion_matrix(cm, classes, family, model, output_path):
    fig, ax = plt.subplots(figsize=(5, 4.5))

    ax.imshow(
        np.array(cm),
        cmap="Blues"
    )

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))

    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reviewers' label")

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                cm[i][j],
                ha="center",
                va="center"
            )

    ax.set_title(
        f"{family} / {model}\nLeave-one-participant-out"
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            default=lambda value: (
                value.item()
                if isinstance(value, np.generic)
                else str(value)
            ),
            allow_nan=True
        )


def train_family(
    family,
    df,
    cfg,
    classes,
    models,
    seed,
    n_boot,
    device,
    tag,
    excluded,
    output_dir
):
    spec = FAMILIES[family]
    feature_set_name = spec["set"]

    sets = feature_sets(df, cfg)

    if feature_set_name not in sets:
        print(
            f"Skipping {family}: "
            f"feature set '{feature_set_name}' is not available."
        )
        return None

    features = sets[feature_set_name]

    if not features:
        print(f"Skipping {family}: no usable features.")
        return None

    if family == "independent":
        if any(feature in CD_COLS for feature in features):
            raise ValueError(
                "Independent model contains ConfiDetect features."
            )

    if family == "confidetect_based":
        if not all(feature in features for feature in CD_COLS):
            raise ValueError(
                "ConfiDetect-based model requires all three "
                "ConfiDetect probability features."
            )

    validate_labels(df, classes)

    videos, counts, ceiling, one_video_classes = describe_dataset(
        df,
        classes
    )

    print(f"\n=== {family} ===")
    print(spec["meaning"])
    print("Windows:", len(df))
    print("Participants:", len(videos))
    print("Videos per class:", counts)
    print("Features:", len(features))

    if ceiling is not None:
        print(
            "LOPO ceiling for these participant labels:",
            round(ceiling, 3)
        )

    if one_video_classes:
        print(
            "Classes with only one video:",
            one_video_classes
        )

    results = []
    stored = {}

    for model_name in models:
        print(f"\nTraining and evaluating {model_name}...")

        result, win, vid, cm = evaluate_config(
            df,
            features,
            model_name,
            classes,
            seed,
            n_boot,
            device
        )

        result["feature_set"] = feature_set_name
        result["family"] = family

        results.append(result)
        stored[model_name] = (win, vid, cm)

        print(
            f"{model_name:7s} "
            f"video macro-F1: {result['video_macro_f1']:.3f} "
            f"({result['video_f1_ci_low']:.3f} to "
            f"{result['video_f1_ci_high']:.3f})  "
            f"window macro-F1: {result['window_macro_f1']:.3f}  "
            f"majority: {result['majority_video_macro_f1']:.3f}"
        )

    if not results:
        print(f"No models were evaluated for {family}.")
        return None

    results_df = pd.DataFrame(results)

    model_order = {
        "logreg": 0,
        "rf": 1,
        "xgb": 2
    }

    ranked = results_df.sort_values(
        ["video_macro_f1", "window_macro_f1"],
        ascending=False
    )

    highest_score = ranked["video_macro_f1"].iloc[0]

    tied = ranked[
        ranked["video_macro_f1"] >= highest_score - 1e-9
    ].copy()

    tied["model_order"] = (
        tied["model"].map(model_order)
    )

    best_model = (
        tied.sort_values(
            ["window_macro_f1", "model_order"],
            ascending=[False, True]
        )
        .iloc[0]["model"]
    )

    print(
        f"\nSelected model for {family}: {best_model}"
    )

    print(
        "Selection is based on the same LOPO results being reported. "
        "Treat the selected score as exploratory, not as an independent "
        "estimate of final performance."
    )

    win, vid, cm = stored[best_model]

    suffix = f"_{tag}" if tag else ""

    win_path = os.path.join(
        output_dir,
        f"own_cv_predictions_windows_{family}{suffix}.csv"
    )

    video_path = os.path.join(
        output_dir,
        f"own_cv_predictions_videos_{family}{suffix}.csv"
    )

    win.to_csv(
        win_path,
        index=False
    )

    human_labels = (
        df.groupby("participant")["label"]
        .first()
    )

    vid = vid.copy()

    vid["reviewers_label"] = (
        vid["participant"].map(human_labels)
    )

    vid.to_csv(
        video_path,
        index=False
    )

    cm_path = os.path.join(
        output_dir,
        f"own_cv_confusion_videos_{family}{suffix}.png"
    )

    save_confusion_matrix(
        cm,
        classes,
        family,
        best_model,
        cm_path
    )

    final_model = make_model(
        best_model,
        seed,
        device
    )

    final_model.fit(
        df[features].values,
        df["label"].values
    )

    if best_model == "xgb":
        final_model.named_steps["clf"].to_cpu()

    model_dir = (
        resolve(cfg, cfg["own"][spec["dir_key"]])
        + suffix
    )

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    joblib.dump(
        final_model,
        os.path.join(model_dir, "model.joblib")
    )

    chosen = (
        results_df[
            results_df["model"] == best_model
        ]
        .iloc[0]
        .to_dict()
    )
    own = cfg["own"]
    own = cfg["own"]

    metadata = {
        "name": "posture_own_v1_" + family,
        "family": family,
        "uses_confidetect_inputs": family == "confidetect_based",
        "model": best_model,
        "feature_set": feature_set_name,
        "features": features,
        "classes": [
            str(value)
            for value in final_model.classes_
        ],
        "window_s": own["window_s"],
        "stride_s": own["stride_s"],
        "analysis_fps": cfg["analysis_fps"],
        "confidetect_model": cfg["module_version"],
        "n_videos": int(len(videos)),
        "n_windows": int(len(df)),
        "videos_per_class": {
            str(key): int(value)
            for key, value in counts.items()
        },
        "excluded_participants": excluded,
        "label_source": (
            "Majority of three reviewers, one label per "
            "whole interview video"
        ),
        "validation": "leave-one-participant-out",
        "status": "preliminary",
        "lopo_ceiling_macro_f1": ceiling,
        "oof_windows_file": os.path.basename(win_path),
        "oof_videos_file": os.path.basename(video_path)
    }

    save_json(
        os.path.join(model_dir, "model_meta.json"),
        metadata
    )

    save_json(
        os.path.join(model_dir, "metrics.json"),
        chosen
    )

    results_df.to_csv(
        os.path.join(model_dir, "cv_results.csv"),
        index=False
    )

    save_json(
        os.path.join(model_dir, "config_used.json"),
        cfg
    )

    card = f"""# posture_own_v1 ({family})

{spec['meaning']}.

Trained on {len(videos)} interview videos ({counts}), using {len(df)} valid windows of {own['window_s']} seconds with a {own['stride_s']}-second stride.

Labels: majority of three reviewers, one Low / Neutral / Confident label per whole interview video.

Model: {best_model}, using {len(features)} features.

Validation: leave-one-participant-out.

Video macro-F1: {chosen['video_macro_f1']:.3f}

95% bootstrap interval: {chosen['video_f1_ci_low']:.3f} to {chosen['video_f1_ci_high']:.3f}

Majority baseline macro-F1: {chosen['majority_video_macro_f1']:.3f}

Highest score possible under LOPO with these participant labels: {ceiling}

Limitations:
- Reviewers rate speech, voice, and engagement as well as posture. This model sees posture and head movement only.
- The number of interview videos and participants is small. Results are preliminary.
- Windows from one video share one human label. Window-level scores are supplementary; video-level scores are more meaningful.
- The selected model was chosen using the same LOPO results being reported, so its selected score may be optimistic.
"""

    with open(
        os.path.join(model_dir, "model_card.md"),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(card)

    write_run_info(
        cfg,
        model_dir,
        {
            "script": "14_train_own_model.py",
            "family": family,
            "selected": [feature_set_name, best_model]
        }
    )

    print(
        f"\nSaved {family} model to: {model_dir}"
    )

    return {
        "model": best_model,
        "dir": model_dir,
        "n_videos": int(len(videos)),
        "n_windows": int(len(df))
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cpu",
        action="store_true"
    )

    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--allow-small",
        action="store_true"
    )

    parser.add_argument(
        "--exclude-ties",
        action="store_true"
    )

    parser.add_argument(
        "--windows",
        default=None
    )

    parser.add_argument(
        "--tag",
        default=""
    )

    parser.add_argument(
        "--model",
        default=None,
        choices=["logreg", "rf", "xgb"]
    )

    parser.add_argument(
        "--families",
        nargs="*",
        default=list(FAMILIES),
        choices=list(FAMILIES)
    )

    args = parser.parse_args()

    if args.n_boot <= 0:
        raise SystemExit("--n-boot must be greater than zero.")

    cfg = load_config()

    own = cfg["own"]
    classes = list(own["classes"])
    seed = cfg["seed"]

    if len(classes) < 2:
        raise SystemExit(
            "At least two classes must be configured."
        )

    device = choose_device(args.cpu)

    print("XGBoost device:", device)

    windows_path = (
        args.windows
        or resolve(cfg, own["windows_out"])
    )

    if not os.path.exists(windows_path):
        raise FileNotFoundError(
            f"Could not find windows CSV: {windows_path}"
        )

    raw = pd.read_csv(windows_path)

    total_windows = len(raw)

    df = load_windows(windows_path)

    valid_windows = len(df)

    print(
        f"Windows: {total_windows} total, "
        f"{valid_windows} valid with labels."
    )

    excluded = []

    if args.exclude_ties:
        df, excluded = exclude_tie_participants(
            df,
            cfg
        )

        print(
            "Excluded all-different participants:",
            excluded
        )

    if df.empty:
        raise SystemExit(
            "No valid labelled windows remain after filtering."
        )

    validate_labels(
        df,
        classes
    )

    all_videos, all_counts, all_ceiling, one_video = describe_dataset(
        df,
        classes
    )

    print("Videos per class:", all_counts)

    print(
        "LOPO ceiling for these labels:",
        None if all_ceiling is None else round(all_ceiling, 3)
    )

    if one_video:
        print(
            "Classes with only one video:",
            one_video
        )

    enough = (
        len(all_videos) >= 6
        and sum(value >= 2 for value in all_counts.values()) >= 2
    )

    if not enough and not args.allow_small:
        raise SystemExit(
            "Too few labelled videos for a meaningful validation. "
            "The suggested minimum is about 6 videos, with at least "
            "2 classes containing 2 or more videos. "
            "Use --allow-small to run an exploratory evaluation anyway."
        )

    models = (
        [args.model]
        if args.model
        else available_models()
    )

    if not models:
        raise SystemExit(
            "No supported models are available."
        )

    print("Models:", models)

    output_dir = out_dir(cfg)

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    suffix = f"_{args.tag}" if args.tag else ""

    all_results = []
    summary = {}

    for family in args.families:
        if family == "independent":
            family_df = df.copy()

        elif family == "confidetect_based":
            missing_cd = [
                col for col in CD_COLS
                if col not in df.columns
            ]

            if missing_cd:
                print(
                    "Skipping confidetect_based: "
                    f"missing columns {missing_cd}"
                )
                continue

            cd_values = df[CD_COLS].apply(
                pd.to_numeric,
                errors="coerce"
            )

            complete_cd = np.isfinite(
                cd_values.to_numpy(dtype=float)
            ).all(axis=1)

            family_df = df.loc[complete_cd].copy()

            family_df[CD_COLS] = cd_values.loc[
                complete_cd
            ]

            print(
                f"ConfiDetect-based family: "
                f"{len(family_df)} of {len(df)} valid windows "
                "have complete ConfiDetect probabilities."
            )

        else:
            continue

        if family_df.empty:
            print(
                f"Skipping {family}: no usable windows."
            )
            continue

        validate_labels(
            family_df,
            classes
        )

        result = train_family(
            family=family,
            df=family_df,
            cfg=cfg,
            classes=classes,
            models=models,
            seed=seed,
            n_boot=args.n_boot,
            device=device,
            tag=args.tag,
            excluded=excluded,
            output_dir=output_dir
        )

        if result is not None:
            summary[family] = result

            results_path = os.path.join(
                result["dir"],
                "cv_results.csv"
            )

            all_results.append(
                pd.read_csv(results_path)
            )

    if all_results:
        combined = pd.concat(
            all_results,
            ignore_index=True
        )

        combined.to_csv(
            os.path.join(
                output_dir,
                f"own_cv_results{suffix}.csv"
            ),
            index=False
        )

    print(
        "\nTraining summary:\n",
        json.dumps(summary, indent=2)
    )


if __name__ == "__main__":
    main()
