# posture_v0.1 model card

## Model
Random Forest classifier with 300 trees, balanced class weights and seed 42.

## Preprocessing
Median imputation fitted independently within each training fold during evaluation. The final saved model is fitted on the complete dataset.

## Training data
ConfiDetect posture table with 5949 rows.

Class counts:
- Confident: 3132
- Neutral: 1662
- Low: 1155

## Features
Feature set: upper_body

- eye_shoulder_y_ratio
- shoulder_y_diff
- nose_eye_center_offset_x
- shoulder_span
- eye_distance
- head_tilt_angle
- eye_distance_ratio
- shoulder_slope

## Output
Probability estimates for Low, Neutral and Confident posture-rule classes.

## Evaluation
Method: blocked 10-fold row-level cross-validation.

Macro-F1: 0.677

Majority-class baseline macro-F1: 0.230

Evaluation unit: individual dataset rows.

Participant-independent validation: not performed because the dataset does not provide participant or recording identifiers.

## Limitations and intended use
- ConfiDetect labels are posture-rule labels, not independent human confidence ratings.
- The dataset does not provide participant or recording identifiers.
- Consecutive rows may be correlated; blocked row-level evaluation does not establish generalization to unseen participants.
- The upper_body feature set is intended for videos where the camera may not capture arms, wrists and hips.
- ConfiDetect Neutral is not equivalent to the Neutral class assigned by our human raters.
- This model is a posture specialist feasibility component, not a standalone human confidence estimator.
- Final system confidence evaluation must use our own human-labelled recordings.
