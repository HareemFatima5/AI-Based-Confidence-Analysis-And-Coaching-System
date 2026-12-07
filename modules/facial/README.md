# Unified facial features and Indian visual model

Separate features live in eye_gaze.py, facial_expressions.py, and head_pose.py.
extract_features.py runs all three in one face-detection pass and writes
per-frame, per-segment, and baseline-delta outputs. predict.py scores the
per-frame rows using the Kaggle model.

## Kaggle training

The Indian dataset has frame images and binary labels (0/1). Its README says
labels were assigned from expression, face direction, and eye movement. This
notebook therefore trains a binary feasibility model, not a validated
confidence measure and not the final low/medium/high classifier.

Upload the Indian Data folder to Kaggle, preserving candidate_frames/ and
labeled_dataset/. Open train_indian_facial_model_kaggle.ipynb, attach the
dataset, enable Internet for package and model downloads, and run all cells.
The notebook detects the dataset automatically, skips missing labels/images
and undetected faces, and evaluates with candidate-grouped folds.

The notebook writes /kaggle/working/indian_facial_model_v0.1.zip. Download it
from Kaggle's notebook Output panel. It contains facial_model.joblib,
model_meta.json, metrics.json, and README.txt.

## Use in the app

The React frontend cannot load a joblib file directly. The Python backend
loads it, extracts matching per-frame features, averages probabilities for
each answer, and returns them to React. Current upload/analysis API endpoints
still need to be wired to these modules.

For the final Low/Medium/High model, collect independent three-level human
ratings, merge those ratings with segment-level audio, posture, gaze,
expression, and head-pose features, then use train_model.py. Keep every
participant's segments in the same train/test fold.
