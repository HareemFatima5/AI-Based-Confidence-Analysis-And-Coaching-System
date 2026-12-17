import json
import os
import numpy as np
import pandas as pd
from common import load_config, resolve, out_dir, write_run_info
from labels_logic import normalize_label, final_label, icc_two_way, pairwise_agreement, CLASSES

cfg = load_config()
src = resolve(cfg, cfg["own"]["ratings"])
if not os.path.exists(src):
    raise SystemExit("ratings file not found: " + src)
df = pd.read_csv(src, dtype=str)
rcols = [c for c in df.columns if c.lower().startswith("reviewer")]
if len(rcols) < 2:
    raise SystemExit("need columns reviewer_1, reviewer_2, reviewer_3")

rows = []
for _, r in df.iterrows():
    labs = [normalize_label(r[c]) for c in rcols]
    fl, how = final_label(labs)
    row = {"participant": r["participant"].strip()}
    for c, l in zip(rcols, labs):
        row[c] = l
    row["final_label"] = fl
    row["agreement"] = how
    row["included"] = fl in CLASSES
    row["participant_speaks"] = (r.get("participant_speaks") or "more") if isinstance(r.get("participant_speaks"), str) else "more"
    row["speakers"] = r.get("speakers") if isinstance(r.get("speakers"), str) else ""
    row["note"] = r.get("note") if isinstance(r.get("note"), str) else ""
    rows.append(row)
out = pd.DataFrame(rows)
dest = resolve(cfg, cfg["own"]["labels_out"])
os.makedirs(os.path.dirname(dest), exist_ok=True)
out.to_csv(dest, index=False)

num = {"Low": 1, "Neutral": 2, "Confident": 3}
rated = [[l for l in out.loc[i, rcols].tolist()] for i in out.index]
full = [[num[l] for l in labs] for labs in rated if all(l in num for l in labs) and len(labs) == len(rcols)]
rel = {
    "n_videos": int(len(out)),
    "n_included": int(out["included"].sum()),
    "class_counts_final": out[out["included"]]["final_label"].value_counts().to_dict(),
    "excluded": out.loc[~out["included"], "participant"].tolist(),
    "agreement_types": out["agreement"].value_counts().to_dict(),
    "pairwise_percent_agreement": pairwise_agreement(rated),
    "icc": icc_two_way(np.array(full)) if len(full) >= 3 else None,
    "icc_target": 0.50,
}
with open(os.path.join(out_dir(cfg), "own_label_reliability.json"), "w") as f:
    json.dump(rel, f, indent=2)
write_run_info(cfg, out_dir(cfg), {"script": "12_prepare_labels.py"})
print(out.to_string(index=False))
print(json.dumps(rel, indent=2))
