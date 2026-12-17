import argparse
import glob
import json
import os
import joblib
import numpy as np
import pandas as pd
from common import load_config, resolve, out_dir, model_dir, write_run_info
from extract import detect_video
from window_features import make_windows

ap = argparse.ArgumentParser()
ap.add_argument("--participants", nargs="*", default=None)
ap.add_argument("--videos", default=None)
ap.add_argument("--no-diarize", action="store_true")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

cfg = load_config()
own = cfg["own"]
labels = pd.read_csv(resolve(cfg, own["labels_out"]))
labels = labels[labels["included"].astype(bool)]
if args.participants:
    labels = labels[labels["participant"].isin(args.participants)]
vdir = args.videos or resolve(cfg, own["videos"])
cache = resolve(cfg, own["cache"])
os.makedirs(cache, exist_ok=True)
diag = out_dir(cfg, "own_speakers")

cd_model, cd_features = None, None
cd_path = os.path.join(model_dir(cfg), "model.joblib")
if os.path.exists(cd_path):
    cd_model = joblib.load(cd_path)
    with open(os.path.join(model_dir(cfg), "model_meta.json")) as f:
        cd_features = json.load(f)["features"]
else:
    print("ConfiDetect model not found, run 04_train_posture_model.py first. cd_ features will be empty.")

embedder = None
device = "cpu"
if not args.cpu and not args.no_diarize:
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"


def find_video(pid):
    for pat in (f"{pid}_interview.*", f"{pid}.*"):
        hits = [h for h in sorted(glob.glob(os.path.join(vdir, pat))) if not h.lower().endswith((".csv", ".json"))]
        if hits:
            return hits[0]
    return None


all_rows = []
summary = []
for _, lab in labels.iterrows():
    pid = lab["participant"]
    vp = find_video(pid)
    if vp is None:
        print("missing video for", pid)
        summary.append({"participant": pid, "status": "missing video"})
        continue
    cp = os.path.join(cache, f"{pid}_pose.npz")
    if os.path.exists(cp) and not args.force:
        z = np.load(cp, allow_pickle=True)
        times, lms, det, meta = z["times"], z["lms"], z["det"], json.loads(str(z["meta"]))
    else:
        times, lms, det, meta = detect_video(vp, cfg)
        np.savez_compressed(cp, times=times, lms=lms, det=det, meta=json.dumps(meta))

    sp_path = os.path.join(cache, f"{pid}_speakers.json")
    forced = None
    if isinstance(lab.get("speakers"), str) and lab["speakers"].strip() in ("1", "2"):
        forced = int(lab["speakers"].strip())
    intervals, sp_info = None, {"note": "diarization skipped"}
    if not args.no_diarize:
        if os.path.exists(sp_path) and not args.force:
            with open(sp_path) as f:
                res = json.load(f)
        else:
            from speakers import Embedder, participant_intervals, plot_turns
            if embedder is None:
                embedder = Embedder(device)
            res = participant_intervals(vp, cfg, embedder, str(lab.get("participant_speaks", "more")), forced)
            with open(sp_path, "w") as f:
                json.dump(res, f)
            if res["turns"]:
                plot_turns(res["turns"], res["duration_s"], os.path.join(diag, f"{pid}_speakers.png"),
                           f"{pid}: voices found {res['info']['n_speakers']}, similarity {res['info']['similarity']}")
        intervals = None if res["intervals"] is None else [tuple(x) for x in res["intervals"]]
        sp_info = res["info"]

    rows = make_windows(times, lms, det, intervals, cfg, cd_model, cd_features)
    n_valid = sum(r["valid"] for r in rows)
    for r in rows:
        r.update({"participant": pid, "label": lab["final_label"], "video": os.path.basename(vp)})
    all_rows.extend(rows)
    summary.append({
        "participant": pid, "label": lab["final_label"], "video": os.path.basename(vp),
        "duration_s": round(float(times[-1]), 1) if len(times) else 0.0,
        "pose_detect_rate": round(float(det.mean()), 3) if len(det) else 0.0,
        "n_speakers": sp_info.get("n_speakers"), "speaker_similarity": sp_info.get("similarity"),
        "participant_speaks": sp_info.get("participant_speaks"),
        "windows_total": len(rows), "windows_valid": n_valid,
        "status": "ok" if n_valid >= 3 else "too few valid windows",
    })
    print(summary[-1])

df = pd.DataFrame(all_rows)
lead = ["participant", "label", "video", "w_start", "w_end", "valid", "coverage", "detection_rate", "n_frames"]
if len(df):
    df = df[lead + [c for c in df.columns if c not in lead]]
df.to_csv(resolve(cfg, own["windows_out"]), index=False)
pd.DataFrame(summary).to_csv(os.path.join(out_dir(cfg), "own_videos_summary.csv"), index=False)
write_run_info(cfg, out_dir(cfg), {"script": "13_build_own_dataset.py", "n_videos": len(summary), "diarization_device": device})
print(pd.DataFrame(summary).to_string(index=False))
