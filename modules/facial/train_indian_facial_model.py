"""Kaggle-ready Indian visual model trainer.

The source dataset has frame-level binary labels (0/1). This trains a
preliminary binary classifier from MediaPipe face features; it does not
produce low/medium/high labels.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Kaggle input is discovered automatically. Set DATASET_ROOT to override.
DATASET_ROOT = os.environ.get("DATASET_ROOT", "").strip()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/kaggle/working/indian_facial_model_v0.1"))
MODEL_PATH_OVERRIDE = os.environ.get("FACE_MODEL_PATH", "").strip()
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
RANDOM_SEED = 42
N_SPLITS = 5
VERSION = "indian_facial_binary_v0.1"
try:
    REPO_ROOT = Path(__file__).resolve().parents[2]
except NameError:
    REPO_ROOT = Path.cwd()

ACTION_NAMES = [
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "jawOpen", "browInnerUp", "browDownLeft", "browDownRight",
    "browOuterUpLeft", "browOuterUpRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeSquintLeft", "eyeSquintRight",
]
FEATURE_COLUMNS = [
    "gaze_offset_x", "gaze_offset_y", "eye_contact_proxy",
    "pitch_deg", "yaw_deg", "roll_deg", *ACTION_NAMES,
]
POSE_IDS = (1, 152, 33, 263, 61, 291)
POSE_MODEL = np.array([
    (0.0, 0.0, 0.0), (0.0, -63.6, -12.5), (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0), (-28.9, -28.9, -24.1), (28.9, -28.9, -24.1),
], dtype=np.float64)


def find_dataset_root() -> Path:
    if DATASET_ROOT:
        root = Path(DATASET_ROOT)
        if (root / "candidate_frames").is_dir() and (root / "labeled_dataset").is_dir():
            return root
        raise FileNotFoundError(
            "DATASET_ROOT must contain candidate_frames/ and labeled_dataset/."
        )
    roots = [Path("/kaggle/input"), Path.cwd(), REPO_ROOT]
    for search_root in roots:
        if not search_root.exists():
            continue
        for labels_dir in search_root.rglob("labeled_dataset"):
            if (labels_dir.parent / "candidate_frames").is_dir():
                return labels_dir.parent
        if (search_root / "candidate_frames").is_dir() and (search_root / "labeled_dataset").is_dir():
            return search_root
    raise FileNotFoundError(
        "Could not find Indian Data with candidate_frames/ and labeled_dataset/. "
        "Attach the dataset to Kaggle or set DATASET_ROOT."
    )


def get_face_model(dataset_root: Path) -> Path:
    if MODEL_PATH_OVERRIDE and Path(MODEL_PATH_OVERRIDE).is_file():
        return Path(MODEL_PATH_OVERRIDE)
    for path in dataset_root.rglob("face_landmarker.task"):
        return path
    path = Path("/kaggle/working/face_landmarker.task")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Downloading MediaPipe Face Landmarker task model...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def make_landmarker(model_path: Path):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def _iris_offset(landmarks: np.ndarray, eye: tuple) -> tuple[float, float]:
    corner_a, corner_b, lid_top, lid_bottom, iris_ids = eye
    a, b = landmarks[corner_a, :2], landmarks[corner_b, :2]
    top, bottom = landmarks[lid_top, :2], landmarks[lid_bottom, :2]
    iris = landmarks[list(iris_ids), :2].mean(axis=0)
    eye_width = max(float(np.linalg.norm(b - a)), 1e-6)
    eye_height = max(float(np.linalg.norm(bottom - top)), eye_width * 0.08)
    return (
        float((iris[0] - (a[0] + b[0]) / 2.0) / eye_width),
        float((iris[1] - (top[1] + bottom[1]) / 2.0) / eye_height),
    )


def extract_frame_features(image_bgr: np.ndarray, landmarker) -> dict[str, float] | None:
    height, width = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(image)
    if not result.face_landmarks:
        return None
    landmarks = np.asarray(
        [[point.x, point.y, point.z] for point in result.face_landmarks[0]],
        dtype=np.float64,
    )
    left = _iris_offset(landmarks, (33, 133, 159, 145, (468, 469, 470, 471, 472)))
    right = _iris_offset(landmarks, (362, 263, 386, 374, (473, 474, 475, 476, 477)))
    gaze_x = float(np.mean(np.abs([left[0], right[0]])))
    gaze_y = float(np.mean(np.abs([left[1], right[1]])))

    image_points = np.asarray(
        [(landmarks[i, 0] * width, landmarks[i, 1] * height) for i in POSE_IDS],
        dtype=np.float64,
    )
    focal = float(width)
    camera = np.array(
        [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    ok, rotation, _ = cv2.solvePnP(
        POSE_MODEL, image_points, camera, np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    pose = {"pitch_deg": np.nan, "yaw_deg": np.nan, "roll_deg": np.nan}
    if ok:
        matrix, _ = cv2.Rodrigues(rotation)
        x_deg, y_deg, z_deg = (float(v) for v in cv2.RQDecomp3x3(matrix)[0])
        pose = {"pitch_deg": x_deg, "yaw_deg": y_deg, "roll_deg": z_deg}

    blendshapes = {}
    if result.face_blendshapes:
        blendshapes = {
            item.category_name: float(item.score)
            for item in result.face_blendshapes[0]
        }
    features = {
        "gaze_offset_x": gaze_x,
        "gaze_offset_y": gaze_y,
        "eye_contact_proxy": float(gaze_x <= 0.25 and gaze_y <= 0.35),
        **pose,
        **{name: blendshapes.get(name, 0.0) for name in ACTION_NAMES},
    }
    return features


def frame_index_from_name(filename: str) -> int | None:
    numbers = re.findall(r"\d+", Path(filename).stem)
    return int(numbers[-1]) if numbers else None


def build_image_index(candidate_dir: Path) -> dict[int, Path]:
    image_index = {}
    for path in candidate_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        frame_index = frame_index_from_name(path.name)
        if frame_index is not None:
            image_index.setdefault(frame_index, path)
    return image_index


def load_label_rows(dataset_root: Path) -> tuple[pd.DataFrame, dict]:
    labels_dir = dataset_root / "labeled_dataset"
    frames_root = dataset_root / "candidate_frames"
    candidate_dirs = {path.name.upper(): path for path in frames_root.iterdir() if path.is_dir()}
    image_indices = {key: build_image_index(value) for key, value in candidate_dirs.items()}
    records, audit = [], {
        "candidate_csvs": 0, "csv_rows": 0, "missing_label": 0,
        "invalid_label": 0, "missing_frame_name": 0, "missing_image": 0,
    }
    for csv_path in sorted(labels_dir.glob("*.csv")):
        audit["candidate_csvs"] += 1
        candidate = csv_path.stem.upper()
        candidate_folder = candidate_dirs.get(candidate)
        if candidate_folder is None:
            continue
        try:
            table = pd.read_csv(csv_path, dtype=str, keep_default_na=False, on_bad_lines="skip")
        except Exception as exc:
            print(f"Skipping unreadable CSV {csv_path.name}: {exc}")
            continue
        columns = {str(column).strip().lower(): column for column in table.columns}
        frame_col, label_col = columns.get("frame"), columns.get("label")
        if frame_col is None or label_col is None:
            print(f"Skipping {csv_path.name}: expected Frame and Label columns.")
            continue
        audit["csv_rows"] += len(table)
        for _, row in table.iterrows():
            label_text = str(row[label_col]).strip()
            if not label_text:
                audit["missing_label"] += 1
                continue
            label_num = pd.to_numeric(label_text, errors="coerce")
            if pd.isna(label_num) or int(float(label_num)) not in (0, 1):
                audit["invalid_label"] += 1
                continue
            frame_name = str(row[frame_col]).strip()
            if not frame_name:
                audit["missing_frame_name"] += 1
                continue
            frame_index = frame_index_from_name(frame_name)
            image_path = image_indices[candidate].get(frame_index) if frame_index is not None else None
            if image_path is None:
                audit["missing_image"] += 1
                continue
            records.append({
                "candidate_id": candidate,
                "frame_name": frame_name,
                "image_path": str(image_path),
                "label": int(float(label_num)),
            })
    data = pd.DataFrame(records).drop_duplicates(["candidate_id", "frame_name"])
    if data.empty:
        raise ValueError("No usable labeled frames found. Check the Kaggle dataset layout.")
    return data, audit


def make_models():
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced", max_iter=3000, random_state=RANDOM_SEED,
            )),
        ]),
        "extra_trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("classifier", ExtraTreesClassifier(
                n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_SEED,
            )),
        ]),
    }


def evaluate_model(name, estimator, X, y, groups):
    split_count = min(N_SPLITS, len(np.unique(groups)))
    splitter = StratifiedGroupKFold(
        n_splits=split_count, shuffle=True, random_state=RANDOM_SEED,
    )
    oof_pred = np.full(len(y), -1, dtype=int)
    oof_prob = np.full(len(y), np.nan, dtype=float)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        if set(np.unique(y[train_idx])) != {0, 1}:
            raise ValueError(
                f"{name}: fold {fold} training split does not contain both labels. "
                "Need more candidates with examples of each label."
            )
        estimator.fit(X.iloc[train_idx], y[train_idx])
        oof_pred[test_idx] = estimator.predict(X.iloc[test_idx]).astype(int)
        classes = list(estimator.named_steps["classifier"].classes_)
        positive_index = classes.index(1)
        oof_prob[test_idx] = estimator.predict_proba(X.iloc[test_idx])[:, positive_index]
    return {
        "name": name,
        "macro_f1": float(f1_score(y, oof_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, oof_pred)),
        "accuracy": float(accuracy_score(y, oof_pred)),
        "predictions": oof_pred,
        "probabilities": oof_prob,
        "folds": split_count,
    }


def main():
    dataset_root = find_dataset_root()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Dataset: {dataset_root}")
    labels, audit = load_label_rows(dataset_root)
    print(f"Mapped labeled frames: {len(labels)}")
    print(f"Label counts: {labels['label'].value_counts().sort_index().to_dict()}")
    print(f"Input audit: {json.dumps(audit, indent=2)}")

    model_path = get_face_model(dataset_root)
    landmarker = make_landmarker(model_path)
    feature_rows, undetected = [], 0
    try:
        for index, row in labels.iterrows():
            image = cv2.imread(row["image_path"])
            if image is None:
                undetected += 1
                continue
            features = extract_frame_features(image, landmarker)
            if features is None:
                undetected += 1
                continue
            feature_rows.append({
                "candidate_id": row["candidate_id"],
                "frame_name": row["frame_name"],
                "label": int(row["label"]),
                **features,
            })
            if (len(feature_rows) + undetected) % 250 == 0:
                print(f"Processed {len(feature_rows) + undetected}/{len(labels)} frames...")
    finally:
        landmarker.close()

    frame_data = pd.DataFrame(feature_rows)
    if frame_data.empty:
        raise ValueError("Face Landmarker detected no usable faces.")
    frame_data = frame_data.replace([np.inf, -np.inf], np.nan)
    usable_features = frame_data[FEATURE_COLUMNS].notna().any(axis=1)
    frame_data = frame_data.loc[usable_features].reset_index(drop=True)
    print(f"Frames with a detected face: {len(frame_data)}; undetected/unreadable: {undetected}")
    print(f"Usable labels: {frame_data['label'].value_counts().sort_index().to_dict()}")
    if set(frame_data["label"].unique()) != {0, 1}:
        raise ValueError("After face detection, the training table must still contain labels 0 and 1.")

    X = frame_data[FEATURE_COLUMNS].astype(float)
    y = frame_data["label"].astype(int).to_numpy()
    groups = frame_data["candidate_id"].astype(str).to_numpy()
    if len(np.unique(groups)) < 3:
        raise ValueError("Need at least three distinct candidates for held-out evaluation.")

    scores = []
    for name, estimator in make_models().items():
        score = evaluate_model(name, estimator, X, y, groups)
        scores.append(score)
        print(f"{name}: macro-F1={score['macro_f1']:.3f}, "
              f"balanced accuracy={score['balanced_accuracy']:.3f}, "
              f"accuracy={score['accuracy']:.3f} ({score['folds']} candidate-grouped folds)")
    best = max(scores, key=lambda item: item["macro_f1"])
    best_name = best["name"]
    final_model = make_models()[best_name]
    final_model.fit(X, y)

    class_names = {"0": "not_confident", "1": "confident"}
    metrics = {
        "model_version": VERSION,
        "target": "dataset binary label",
        "class_mapping": class_names,
        "dataset": "Indian Candidate Confidence Level Estimation",
        "n_frames": int(len(frame_data)),
        "n_candidates": int(len(np.unique(groups))),
        "class_counts": {str(k): int(v) for k, v in frame_data["label"].value_counts().sort_index().items()},
        "evaluation": "StratifiedGroupKFold; all frames from a candidate kept in one fold",
        "n_splits": int(best["folds"]),
        "selected_model": best_name,
        "models": {
            item["name"]: {
                "macro_f1": item["macro_f1"],
                "balanced_accuracy": item["balanced_accuracy"],
                "accuracy": item["accuracy"],
            } for item in scores
        },
        "confusion_matrix_labels": [0, 1],
        "confusion_matrix": confusion_matrix(y, best["predictions"], labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y, best["predictions"], labels=[0, 1],
            target_names=["not_confident", "confident"],
            output_dict=True, zero_division=0,
        ),
        "feature_columns": FEATURE_COLUMNS,
        "limitations": [
            "This source dataset supplies binary labels only; it cannot train low/medium/high classes.",
            "The dataset documentation says labels were assigned from facial expression, face direction, and eye movement cues, so this is feasibility evidence rather than independent ground truth.",
            "Evaluation holds out candidate identities; it is still a small dataset with 21 candidates.",
        ],
    }
    joblib.dump(final_model, OUTPUT_DIR / "facial_model.joblib")
    (OUTPUT_DIR / "model_meta.json").write_text(json.dumps({
        "model_version": VERSION,
        "model_type": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "classes": [0, 1],
        "class_names": class_names,
        "prediction_unit": "frame; aggregate frame probabilities over each video segment",
    }, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    frame_data.assign(
        oof_prediction=best["predictions"],
        probability_confident=best["probabilities"],
    ).to_csv(OUTPUT_DIR / "out_of_fold_frame_predictions.csv", index=False)

    readme = """Indian visual model v0.1
Binary classifier: 0 = not_confident, 1 = confident.
Input: per-frame gaze offsets, eye-contact proxy, head yaw/pitch/roll and
MediaPipe facial action blendshapes. The app/backend must generate the exact
feature columns listed in model_meta.json before calling predict_proba.
The React frontend cannot load joblib directly; load it in the Python API and
return prediction probabilities to the frontend. Average frame probabilities
over each answer segment for a segment-level result.
The source dataset's labels were assigned from visual cues, so this artifact is
a preliminary binary feasibility model, not a validated three-level measure.
"""
    (OUTPUT_DIR / "README.txt").write_text(readme, encoding="utf-8")

    zip_path = OUTPUT_DIR.parent / "indian_facial_model_v0.1.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename in ("facial_model.joblib", "model_meta.json", "metrics.json", "README.txt"):
            path = OUTPUT_DIR / filename
            archive.write(path, arcname=f"{OUTPUT_DIR.name}/{path.name}")
    print("\nSaved model bundle:", zip_path)
    try:
        from IPython.display import FileLink, display
        display(FileLink(str(zip_path)))
    except ImportError:
        print("Download the ZIP from the Kaggle notebook Output panel.")


if __name__ == "__main__":
    main()


