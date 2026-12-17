import os
import shutil
import numpy as np
import pandas as pd
import yaml


def build(dest, n_per_class=3, seed=0, with_tie=False):
    src = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    for f in os.listdir(src):
        if f.endswith((".py", ".yaml")) and not f.startswith("test_"):
            shutil.copy(os.path.join(src, f), dest)
    with open(os.path.join(dest, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    own = cfg["own"]
    classes = own["classes"]
    base = list(cfg["video_feature_names"]) + ["head_motion", "head_tilt_abs", "nose_offset_abs", "eye_shoulder_ratio_mean", "eye_shoulder_ratio_std"]
    rng = np.random.default_rng(seed)
    rows, labs = [], []
    k = 0
    for ci, c in enumerate(classes):
        for _ in range(n_per_class):
            k += 1
            pid = f"P{k:02d}"
            n = int(rng.integers(12, 20))
            cdp = np.array([0.2, 0.3, 0.2])
            cdp[ci] += 0.3
            for w in range(n):
                r = {"participant": pid, "label": c, "video": f"{pid}_interview.mp4", "w_start": 5.0 * w, "w_end": 5.0 * w + 10,
                     "valid": bool(rng.random() > 0.2), "coverage": 0.9, "detection_rate": 0.95, "n_frames": 90}
                for b in base:
                    r[b] = float(rng.normal(ci * 0.6, 1.0))
                p = rng.dirichlet(cdp * 5)
                r["cd_p_low"], r["cd_p_neutral"], r["cd_p_confident"] = map(float, p)
                rows.append(r)
            labs.append({"participant": pid, "final_label": c, "included": True, "agreement": "all_differ" if (with_tie and k == 2) else "majority"})
    os.makedirs(os.path.join(dest, "outputs", "posture"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(dest, os.path.dirname(own["windows_out"]), "own_windows.csv") if False else os.path.join(dest, own["windows_out"]), index=False)
    pd.DataFrame(labs).to_csv(os.path.join(dest, own["labels_out"]), index=False)
    return dest
