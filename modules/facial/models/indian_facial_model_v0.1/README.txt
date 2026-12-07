Indian visual model v0.1
Binary classifier: 0 = not_confident, 1 = confident.
Input: per-frame gaze offsets, eye-contact proxy, head yaw/pitch/roll and
MediaPipe facial action blendshapes. The app/backend must generate the exact
feature columns listed in model_meta.json before calling predict_proba.
The React frontend cannot load joblib directly; load it in the Python API and
return prediction probabilities to the frontend. Average frame probabilities
over each answer segment for a segment-level result.
The source dataset's labels were assigned from visual cues, so this artifact is
a preliminary binary feasibility model, not a validated three-level measure.
