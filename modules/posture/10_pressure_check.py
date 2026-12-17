
import os
import numpy as np
import pandas as pd

from common import load_config, out_dir, write_run_info


cfg = load_config()
out = out_dir(cfg)

feat = pd.read_csv(
    os.path.join(out, "posture_features.csv")
)

required = [
    "participant",
    "segment",
    "usable",
    "duration_s",
    "n_frames",
    "detection_rate"
]

missing = [
    c for c in required
    if c not in feat.columns
]

if missing:
    raise ValueError(
        f"Missing columns in posture_features.csv: {missing}"
    )


feat["usable"] = feat["usable"].astype(bool)

if feat["participant"].duplicated().any():
    raise ValueError(
        "Expected one whole-interview row per participant. "
        "Duplicate participant rows were found."
    )


if not feat["segment"].eq("full_interview").all():
    raise ValueError(
        "Expected every row to represent a full interview."
    )


names = cfg["video_feature_names"] + ["posture_prob"]

missing_features = [
    name for name in names
    if name not in feat.columns
]

if missing_features:
    raise ValueError(
        f"Missing posture features: {missing_features}"
    )


usable = feat[feat["usable"]].copy()

rows = []

for name in names:

    values = usable[name].dropna()

    row = {
        "feature": name,
        "n_participants": int(len(values)),
        "mean": float(values.mean()) if len(values) else np.nan,
        "std": float(values.std()) if len(values) > 1 else np.nan,
        "median": float(values.median()) if len(values) else np.nan,
        "min": float(values.min()) if len(values) else np.nan,
        "max": float(values.max()) if len(values) else np.nan
    }

    rows.append(row)


summary = pd.DataFrame(rows)

summary.to_csv(
    os.path.join(
        out,
        "posture_interview_statistics.csv"
    ),
    index=False
)


per_participant = feat[
    [
        "participant",
        "usable",
        "duration_s",
        "n_frames",
        "detection_rate"
    ] + names
].copy()

per_participant.to_csv(
    os.path.join(
        out,
        "posture_per_participant.csv"
    ),
    index=False
)


result = {
    "analysis": "whole_interview_only",
    "baseline_analysis": False,
    "total_participants": int(len(feat)),
    "usable_participants": int(len(usable)),
    "excluded_participants": int(
        (~feat["usable"]).sum()
    ),
    "participants": feat["participant"].tolist(),
    "usable_participants_list": (
        usable["participant"].tolist()
    ),
    "excluded_participants_list": (
        feat.loc[~feat["usable"], "participant"].tolist()
    ),
    "features_analysed": names
}


with open(
    os.path.join(
        out,
        "posture_interview_statistics.json"
    ),
    "w"
) as f:
    import json
    json.dump(result, f, indent=2)


write_run_info(
    cfg,
    out,
    {
        "script": "10_pressure_check.py",
        "n_participants": int(len(usable))
    }
)


print(summary.to_string(index=False))
print("\nInterview validation:")
print(pd.Series(result).to_string())
