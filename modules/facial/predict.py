"""Score extracted per-frame features with the Kaggle-trained binary model."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

def score_frames(frame_csv: Path, model_path: Path, metadata_path: Path):
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    columns = metadata["feature_columns"]
    frames = pd.read_csv(frame_csv)
    missing = [column for column in columns if column not in frames.columns]
    if missing:
        raise ValueError(f"Frame feature file is missing model inputs: {missing}")
    probabilities = model.predict_proba(frames[columns])
    classes = [int(value) for value in model.named_steps["classifier"].classes_]
    class_index = {label: index for index, label in enumerate(classes)}
    frames["prob_not_confident"] = probabilities[:, class_index[0]]
    frames["prob_confident"] = probabilities[:, class_index[1]]
    keys = [column for column in ("participant", "segment") if column in frames.columns]
    summary = frames.groupby(keys, dropna=False)[["prob_not_confident", "prob_confident"]].mean().reset_index()
    return frames, summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=ROOT / "modules/facial/outputs/facial_frames.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "modules/facial/models/indian_facial_model_v0.1/facial_model.joblib")
    parser.add_argument("--metadata", type=Path, default=ROOT / "modules/facial/models/indian_facial_model_v0.1/model_meta.json")
    parser.add_argument("--output", type=Path, default=ROOT / "modules/facial/outputs")
    args = parser.parse_args()
    _, summary = score_frames(args.frames, args.model, args.metadata)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "facial_prediction_by_segment.csv", index=False)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
