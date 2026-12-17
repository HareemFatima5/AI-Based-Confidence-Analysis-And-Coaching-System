# posture_own_v1 (confidetect_based)

posture and head-movement features plus ConfiDetect probabilities.

Trained on 5 interview videos ({'Neutral': 3, 'Low': 1, 'Confident': 1}), using 351 valid windows of 10 seconds with a 5-second stride.

Labels: majority of three reviewers, one Low / Neutral / Confident label per whole interview video.

Model: rf, using 12 features.

Validation: leave-one-participant-out.

Video macro-F1: 0.286

95% bootstrap interval: 0.133 to 1.000

Majority baseline macro-F1: 0.250

Highest score possible under LOPO with these participant labels: 0.3333333333333333

Limitations:
- Reviewers rate speech, voice, and engagement as well as posture. This model sees posture and head movement only.
- The number of interview videos and participants is small. Results are preliminary.
- Windows from one video share one human label. Window-level scores are supplementary; video-level scores are more meaningful.
- The selected model was chosen using the same LOPO results being reported, so its selected score may be optimistic.
