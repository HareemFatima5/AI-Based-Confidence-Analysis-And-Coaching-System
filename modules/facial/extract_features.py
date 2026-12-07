"""Extract face action, gaze and head-pose features into one segment table."""
import argparse
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from modules.facial.common import detect_video, load_segments, select_segment, write_csv
from modules.facial.eye_gaze import extract_eye_gaze
from modules.facial.facial_expressions import ACTION_NAMES, extract_facial_expressions
from modules.facial.head_pose import extract_head_pose

VERSION = "facial_features_v0.1"
FRAME_KEYS = ["gaze_offset_x", "gaze_offset_y", "eye_contact_proxy",
              "yaw_deg", "pitch_deg", "roll_deg", *ACTION_NAMES]
META = ["participant", "segment", "usable", "duration_s", "n_frames", "detection_rate"]
QUALITY = {"participant", "segment", "usable", "duration_s", "n_frames",
           "detection_rate", "module_version", "note"}
FEATURES = [
    "eye_contact_ratio", "gaze_offset_x_mean", "gaze_offset_x_std",
    "gaze_offset_y_mean", "gaze_offset_y_std", "gaze_variability", "gaze_stability",
    "yaw_mean_deg", "yaw_std_deg", "yaw_range_deg",
    "pitch_mean_deg", "pitch_std_deg", "pitch_range_deg",
    "roll_mean_deg", "roll_std_deg", "roll_range_deg", "head_motion_speed_deg_s",
    *[name + suffix for name in ACTION_NAMES for suffix in ("_mean", "_std")],
    "facial_motion",
]
FRAME_COLUMNS = ["participant", "segment", "t_s", "face_detected", *FRAME_KEYS, "module_version"]
SUMMARY_COLUMNS = [*META, *FEATURES, "module_version", "note"]


def summarize(frames, expected, analysis_fps):
    valid = [f for f in frames if f["face_detected"]]
    n = len(valid)
    out = {"n_frames": n, "detection_rate": n / max(expected, 1)}
    for name in FEATURES:
        out[name] = None
    if not valid:
        return out
    gaze = np.asarray([[f["gaze_offset_x"], f["gaze_offset_y"]] for f in valid], dtype=float)
    dispersion = np.linalg.norm(gaze - gaze.mean(axis=0), axis=1)
    out.update({
        "eye_contact_ratio": float(np.mean([f["eye_contact_proxy"] for f in valid])),
        "gaze_offset_x_mean": float(gaze[:, 0].mean()),
        "gaze_offset_x_std": float(gaze[:, 0].std()),
        "gaze_offset_y_mean": float(gaze[:, 1].mean()),
        "gaze_offset_y_std": float(gaze[:, 1].std()),
        "gaze_variability": float(dispersion.mean()),
        "gaze_stability": float(1.0 / (1.0 + dispersion.mean())),
    })
    for axis in ("yaw", "pitch", "roll"):
        values = np.asarray([f[axis + "_deg"] for f in valid if f.get(axis + "_deg") is not None], dtype=float)
        if len(values):
            out[axis + "_mean_deg"] = float(values.mean())
            out[axis + "_std_deg"] = float(values.std())
            out[axis + "_range_deg"] = float(np.ptp(values))
    head = np.asarray([[f["yaw_deg"], f["pitch_deg"], f["roll_deg"]]
                       for f in valid if all(f.get(k) is not None for k in ("yaw_deg", "pitch_deg", "roll_deg"))])
    if len(head) > 1:
        dt = 1.0 / analysis_fps
        out["head_motion_speed_deg_s"] = float(np.mean(np.linalg.norm(np.diff(head, axis=0), axis=1)) / dt)
    for name in ACTION_NAMES:
        vals = np.asarray([f[name] for f in valid], dtype=float)
        out[name + "_mean"], out[name + "_std"] = float(vals.mean()), float(vals.std())
    actions = np.asarray([[f[name] for name in ACTION_NAMES] for f in valid], dtype=float)
    if len(actions) > 1:
        out["facial_motion"] = float(np.linalg.norm(np.diff(actions, axis=0), axis=1).mean())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=Path, default=ROOT / "modules/posture/data/segments.csv")
    parser.add_argument("--videos", type=Path, default=ROOT / "modules/posture/data/videos")
    parser.add_argument("--output", type=Path, default=ROOT / "modules/facial/outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "modules/posture/config.yaml")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "modules/posture"))
    from common import load_config
    cfg = load_config(str(args.config))
    fps = float(cfg["analysis_fps"])
    grouped = load_segments(args.segments, args.videos, cfg.get("max_segment_s", 75))
    summaries, frame_rows = [], []
    for video, segment_rows in grouped.items():
        sampled, meta = detect_video(video, fps, blendshapes=True)
        for seg in segment_rows:
            frames, duration = select_segment(sampled, meta, seg)
            segment_frames = []
            for frame in frames:
                detected = frame["detected"]
                values = {}
                if detected:
                    values.update(extract_eye_gaze(frame["landmarks"]))
                    values.update(extract_head_pose(frame["landmarks"], frame["width"], frame["height"]))
                    values.update(extract_facial_expressions(frame["actions"]))
                item = {"participant": seg["participant"], "segment": seg["segment"],
                        "t_s": frame["t_s"], "face_detected": detected,
                        **{key: values.get(key) for key in FRAME_KEYS}, "module_version": VERSION}
                segment_frames.append(item)
            expected = max(int(math.floor(duration * fps)), 1)
            stats = summarize(segment_frames, expected, fps)
            usable = duration >= cfg["min_segment_s"] and stats["detection_rate"] >= cfg["detection_threshold"]
            summaries.append({"participant": seg["participant"], "segment": seg["segment"],
                              "usable": bool(usable), "duration_s": round(duration, 3), **stats,
                              "module_version": VERSION,
                              "note": "" if usable else ("short" if duration < cfg["min_segment_s"] else "low_detection")})
            frame_rows.extend(segment_frames)
    order = {name: i for i, name in enumerate(("relaxed", "B1", "B2", "B3", "B4"))}
    summaries.sort(key=lambda row: (row["participant"], order[row["segment"]]))
    frame_rows.sort(key=lambda row: (row["participant"], order[row["segment"]], row["t_s"]))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "facial_frames.csv", FRAME_COLUMNS, frame_rows)
    write_csv(args.output / "facial_features.csv", SUMMARY_COLUMNS, summaries)
    baseline = {row["participant"]: row for row in summaries if row["segment"] == "relaxed" and row["usable"]}
    deltas = []
    for row in summaries:
        if row["segment"] == "relaxed":
            continue
        ref = baseline.get(row["participant"])
        delta = {"participant": row["participant"], "segment": row["segment"], "module_version": VERSION}
        for name in FEATURES:
            a, b = row.get(name), ref.get(name) if ref else None
            delta["d_" + name] = a - b if a is not None and b is not None else None
        deltas.append(delta)
    write_csv(args.output / "facial_delta.csv",
              ["participant", "segment", "module_version"] + ["d_" + name for name in FEATURES], deltas)
    print(f"Wrote {len(summaries)} segment rows to {args.output}")


if __name__ == "__main__":
    main()

