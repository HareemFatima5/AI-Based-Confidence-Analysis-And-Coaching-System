
import json
import os
import numpy as np
import pandas as pd

from common import load_config, out_dir, write_run_info


cfg = load_config()
out = out_dir(cfg)

feature_path = os.path.join(
    out,
    "posture_features.csv"
)

feat = pd.read_csv(feature_path)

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


if feat["participant"].duplicated().any():
    duplicates = (
        feat.loc[
            feat["participant"].duplicated(keep=False),
            "participant"
        ]
        .unique()
        .tolist()
    )

    raise ValueError(
        "Expected one whole-interview row per participant. "
        f"Duplicate participants: {duplicates}"
    )


if not feat["segment"].eq("full_interview").all():
    raise ValueError(
        "Expected every segment to be named "
        "'full_interview'. Found unexpected segment names."
    )


usable = feat["usable"].astype(bool)

video_features = [
    name
    for name in cfg["video_feature_names"]
    if name in feat.columns
]

missing_features = [
    name
    for name in cfg["video_feature_names"]
    if name not in feat.columns
]

if missing_features:
    raise ValueError(
        f"Missing video features: {missing_features}"
    )


feature_summary = []

for name in video_features:

    values = feat.loc[usable, name].dropna()

    feature_summary.append({
        "feature": name,
        "n_valid_participants": int(len(values)),
        "mean": float(values.mean()) if len(values) else np.nan,
        "std": float(values.std()) if len(values) > 1 else np.nan,
        "min": float(values.min()) if len(values) else np.nan,
        "max": float(values.max()) if len(values) else np.nan
    })


pd.DataFrame(feature_summary).to_csv(
    os.path.join(out, "posture_interview_feature_summary.csv"),
    index=False
)


result = {
    "interviews_total": int(len(feat)),
    "interviews_usable": int(usable.sum()),
    "interviews_excluded": int((~usable).sum()),
    "participants": feat["participant"].tolist(),
    "participants_without_usable_interview": (
        feat.loc[~usable, "participant"].tolist()
    ),
    "whole_interview_labels_valid": bool(
        feat["segment"].eq("full_interview").all()
    ),
    "video_features_checked": video_features,
    "missing_video_features": missing_features,
    "usable_interview_feature_rows": int(
        feat.loc[usable, video_features].notna().any(axis=1).sum()
    )
}


with open(
    os.path.join(out, "interview_validation.json"),
    "w"
) as f:
    json.dump(result, f, indent=2)


write_run_info(
    cfg,
    out,
    {"script": "08_make_deltas.py"}
)

print(json.dumps(result, indent=2))
