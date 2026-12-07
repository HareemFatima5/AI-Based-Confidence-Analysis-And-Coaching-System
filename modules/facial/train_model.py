"""Train/evaluate a participant-held-out low/medium/high confidence model."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
LABELS = ("low", "medium", "high")
EXCLUDED = {"participant", "segment", "confidence_level", "module_version",
            "usable", "note", "duration_s", "n_frames", "detection_rate"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "modules/facial/data/training_features.csv",
                        help="One row per labeled segment with participant and confidence_level.")
    parser.add_argument("--output", type=Path, default=ROOT / "modules/facial/models/confidence_v0.1")
    args = parser.parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Training table not found: {args.data}. See modules/facial/README.md.")
    df = pd.read_csv(args.data)
    required = {"participant", "confidence_level"}
    if not required.issubset(df.columns):
        raise ValueError("Training CSV must include participant and confidence_level columns.")
    df["confidence_level"] = df["confidence_level"].astype(str).str.strip().str.lower()
    df = df.dropna(subset=["participant", "confidence_level"])
    unexpected = sorted(set(df["confidence_level"]) - set(LABELS))
    if unexpected:
        raise ValueError(f"confidence_level values must be low, medium, or high; got {unexpected}")
    present = set(df["confidence_level"])
    if present != set(LABELS):
        raise ValueError(f"Training data must contain all three classes. Present: {sorted(present)}")
    features = [c for c in df.select_dtypes(include=[np.number]).columns if c not in EXCLUDED]
    if not features:
        raise ValueError("No numeric feature columns found.")
    groups = df["participant"].astype(str).to_numpy()
    if len(set(groups)) < 3:
        raise ValueError("Need at least three distinct participants for participant-held-out evaluation.")
    X, y = df[features], df["confidence_level"].to_numpy()
    classes = list(LABELS)
    predictions = np.full(len(df), "", dtype=object)
    logo = LeaveOneGroupOut()
    for train_idx, test_idx in logo.split(X, y, groups):
        if set(y[train_idx]) != set(LABELS):
            raise ValueError("A participant-held-out training fold lacks a confidence class; add labeled participants.")
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
        ])
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        predictions[test_idx] = pipeline.predict(X.iloc[test_idx])
    macro_f1 = float(f1_score(y, predictions, labels=classes, average="macro", zero_division=0))

    final_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
    ])
    final_model.fit(X, y)
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, args.output / "confidence_model.joblib")
    metrics = {
        "model_version": "confidence_fusion_v0.1",
        "target": "confidence_level",
        "classes": classes,
        "n_rows": int(len(df)),
        "n_participants": int(len(set(groups))),
        "features": features,
        "evaluation": "leave-one-participant-out",
        "macro_f1": macro_f1,
        "confusion_matrix_labels": classes,
        "confusion_matrix": confusion_matrix(y, predictions, labels=classes).tolist(),
        "classification_report": classification_report(y, predictions, labels=classes, output_dict=True, zero_division=0),
        "status": "preliminary; validate on more participants before application use",
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output / "model_meta.json").write_text(json.dumps({
        "name": "confidence_fusion_v0.1", "features": features, "classes": classes,
        "target": "confidence_level", "group_key": "participant",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"macro_f1": macro_f1, "n_rows": len(df),
                      "n_participants": len(set(groups)), "features": features}, indent=2))

if __name__ == "__main__":
    main()
