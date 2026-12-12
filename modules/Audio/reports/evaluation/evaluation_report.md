# Model evaluation (auto-generated)

Model: **gradient_boosting** | status: **failed_test_evaluation**

## Findings
- FINAL MODEL STATUS after the test split: failed_test_evaluation.
- Model MAE 0.338 vs mean-baseline MAE 0.361 vs source-mean-baseline MAE 0.299 (1-3 scale, n=52 test clips).
- MAE(model) - MAE(mean baseline) = -0.022, 95% group-bootstrap interval [-0.075, 0.036] (interval includes 0: no reliable improvement).
- Model does NOT beat the simple 'recording source only' baseline: possible recording-source shortcut / no extra signal from audio features.
- Ceiling effect: 44% of test clips have mean rating >= 2.67.
- Typical single-rater disagreement with the other two raters: MAE = 0.36 (a floor for how well any model can match one rater).
- Features alone predict the recording source with grouped-CV AUC = 0.77.
- Test set has 35 guessed speaker groups; only 11 code-style clips from 1 group(s), so per-source results for that source are very uncertain.

## Proposal criteria
- ICC >= 0.50: single-rater ICC(2,1) = 0.41 -> NOT met; ICC(2,k) of the mean of 3 raters = 0.68 -> met. (computed on the 245 clips where all three raters gave 1-3). The proposal's own 2-rater, 1-5 scale protocol has not been run on this dataset.
- Pearson r >= 0.50 and MAE <= 0.7: NOT evaluated here. This audio-only model uses a different dataset (short TED-LIUM / SEP-28k excerpts) and a 1-3 scale, not interview recordings rated 1-5, so the thresholds cannot be applied or claimed. Our MAE is in 1-3 units.