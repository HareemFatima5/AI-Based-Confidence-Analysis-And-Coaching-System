
import argparse
import glob
import json
import os
import joblib
import numpy as np
import pandas as pd

from common import load_config, resolve, out_dir, model_dir, write_run_info
from extract import detect_video, frame_table, build_segment_rows, shoulders_ok
from features import frame_feature_matrix


ap = argparse.ArgumentParser()
ap.add_argument("--participants", nargs="*", default=None)
ap.add_argument("--videos", default=None)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--force", action="store_true")
ap.add_argument("--max-seconds", type=float, default=None)
args = ap.parse_args()


cfg = load_config()

out = out_dir(cfg)
cache = out_dir(cfg, "cache")
frames_dir = out_dir(cfg, "frames")

vdir = args.videos or resolve(cfg, cfg["paths"]["videos"])


model = None
feature_names = None

mpath = os.path.join(model_dir(cfg), "model.joblib")

if os.path.exists(mpath):
    model = joblib.load(mpath)

    with open(os.path.join(model_dir(cfg), "model_meta.json")) as f:
        feature_names = json.load(f)["features"]
else:
    print("posture_v0.1 not found, posture_prob will be empty")


def find_video(pid):
    hits = sorted(
        glob.glob(os.path.join(vdir, f"{pid}_interview.*"))
    )

    return hits[0] if hits else None


if args.participants:
    participants = args.participants
else:
    participants = sorted({
        os.path.basename(path).rsplit("_interview.", 1)[0]
        for path in glob.glob(os.path.join(vdir, "*_interview.*"))
    })


if not participants:
    raise RuntimeError(
        f"No interview videos found in: {vdir}"
    )


all_rows = []

for pid in participants:

    vp = find_video(pid)

    if vp is None:
        print(f"Missing interview video for {pid}")
        continue

    cp = os.path.join(cache, f"{pid}_interview.npz")

    if (
        os.path.exists(cp)
        and not args.force
        and args.max_seconds is None
    ):
        z = np.load(cp, allow_pickle=True)

        times = z["times"]
        lms = z["lms"]
        det = z["det"]
        meta = json.loads(str(z["meta"]))

    else:
        times, lms, det, meta = detect_video(
            vp,
            cfg,
            use_gpu=args.gpu,
            max_seconds=args.max_seconds
        )

        if args.max_seconds is None:
            np.savez_compressed(
                cp,
                times=times,
                lms=lms,
                det=det,
                meta=json.dumps(meta)
            )

    ft = frame_table(
        pid,
        "interview",
        times,
        lms,
        det,
        cfg
    )

    if feature_names is not None and len(times):

        use = (
            det
            & shoulders_ok(
                lms,
                cfg["hip_visibility_threshold"]
            )
        )

        mat = np.full(
            (len(times), len(feature_names)),
            np.nan
        )

        if use.any():
            mat[use] = frame_feature_matrix(
                lms[use],
                feature_names
            )

        for k, name in enumerate(feature_names):
            ft[name] = mat[:, k]

    ft.to_csv(
        os.path.join(
            frames_dir,
            f"{pid}_interview_frames.csv"
        ),
        index=False
    )

    rows = build_segment_rows(
        pid,
        "interview",
        times,
        lms,
        det,
        meta,
        pd.DataFrame(),
        cfg,
        model,
        feature_names
    )

    all_rows.extend(rows)

    print(
        pid,
        len(times),
        "frames",
        meta["duration_s"],
        "seconds"
    )


cols = [
    "participant",
    "segment",
    "usable",
    "duration_s",
    "n_frames",
    "detection_rate",
    "short",
    "shoulder_instability",
    "shoulder_tilt_deg",
    "torso_lean_deg",
    "movement_speed",
    "head_height_ratio",
    "posture_prob",
    "module_version",
    "note"
]

feat = pd.DataFrame(
    all_rows,
    columns=cols
)

feat = feat.sort_values(
    "participant"
).reset_index(drop=True)

feat.to_csv(
    os.path.join(out, "posture_features.csv"),
    index=False
)

write_run_info(
    cfg,
    out,
    {
        "script": "07_extract_features.py",
        "participants": participants,
        "gpu_delegate": args.gpu
    }
)

print(feat.to_string(index=False))
