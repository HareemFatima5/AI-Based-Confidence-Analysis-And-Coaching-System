# ConfiCoach — external evaluation on Pakistani university students

This offline pipeline evaluates the saved facial, posture, audio and fixed
fusion models already used by ConfiCoach. It does not start the application,
require PostgreSQL or Ollama, retrain the models, modify model files, collect
new recordings, or send recordings to an external service. The pretrained
Whisper weights may need a one-time download if not already cached.
The evaluation target is **human-perceived confidence in the recorded English
answer**, not the speaker's internal confidence or English proficiency.

## 1. Preserve the main branch (Windows CMD)

From your existing clone, with a clean working tree and the latest ConfiCoach
upgrade installed:

```cmd
cd /d D:\Documents\ConfiCoach-Improved
git status
git switch -c feature/pakistani-student-evaluation
```

Extract the supplied upgrade ZIP into this directory, preserving folder paths.
If this branch already exists, use `git switch feature/pakistani-student-evaluation`
instead of creating it again. Use the full cumulative upgrade only when earlier
ConfiCoach upgrades are not installed; otherwise use the evaluation-only ZIP.

The dataset, actual model files and generated reports are intentionally **not**
in the ZIP. Your original cloned repository must contain its trained models,
pose/facial utilities and audio preprocessing module.

## 2. Use the application's existing Python environment

Activate the environment that successfully runs your existing application:

```cmd
.venv\Scripts\activate
python --version
python -m modules.evaluation --help
```

If you used another virtual environment, activate that one instead. If none is
installed, follow the existing application setup in the root README. The
evaluation metrics themselves use Python's standard library; the actual model
inference needs the application's existing dependencies and compatible saved
artifacts. Do not reinstall or retrain models solely to hide a failed preflight.

Run the tests:

```cmd
python -m unittest discover -s tests -p "test_pakistani_evaluation.py"
```

## 3. Prepare a private dataset manifest

Suggested local structure:

```text
ConfiCoach-Improved/
  evaluation_data/
    manifest.csv
    recordings/
      P001/answer1.mp4
      P001/answer1.wav
      P002/answer1.mp4
      P002/answer1.wav
    transcripts/                  optional human verbatim transcripts
    coaching_annotations.csv     optional independent coaching labels
  evaluation_outputs/            created automatically
```

These two root folders are ignored by Git. Use participant IDs, not student names,
CMS IDs or email addresses. Do not put recordings, identifiable transcripts or
ratings in GitHub; retain consent, follow your university's data-handling rules,
and restrict access to local outputs.

Make a copy of the example (the example labels are **fictional**, not actual data):

```cmd
mkdir evaluation_data
copy docs\evaluation_templates\manifest_example.csv evaluation_data\manifest.csv
```

Open the CSV in Excel or a text editor and replace every sample row with your
actual information. Paths may be absolute Windows paths, or relative to the
manifest's directory (or the optional `--data-root`). Save as CSV UTF-8.

If your dataset is already stored as one immediate folder per participant,
with exactly one video and/or one audio file in each folder, optionally generate
an unlabeled manifest automatically:

```cmd
python -m modules.evaluation.prepare_manifest --root "D:\Documents\Pakistani Dataset" --output evaluation_data\manifest.csv
```

Run this instead of copying the template, and then fill the rating columns
yourself. The helper assigns anonymous IDs and marks synchronization unverified;
it refuses multiple video/audio files in one participant directory rather than
guess which files belong together. If you have multiple answers per participant,
create one row per answer manually, reuse the same participant ID and give each
recording a unique ID.

### Manifest columns

| Column | Meaning |
|---|---|
| recording_id | Unique anonymized answer ID, e.g. R001 |
| participant_id | Same anonymous ID across all answers of the same student |
| media_path | Original video or original audio-only recording |
| audio_path | Optional separately recorded audio of the **same** answer; do not add it again as another evaluation row |
| sync_confirmed | Use no unless you manually verified that the two streams have the same time origin and aligned content |
| context | interview, viva, presentation, general, or baseline |
| split | test, development, or train; a participant may occur in exactly one split |
| baseline_id | Optional recording_id of a separate natural-speech baseline from the same participant and split; never an unrelated student or the answer itself |
| confidence_label | Optional independently assigned Low, Medium, High (or 1, 2, 3) |
| confidence_rating | Optional independently agreed numeric 1–3 rating; leave blank to calculate from multiple raters |
| rater_1, rater_2, rater_3 | Human ratings 1, 2, 3 or corresponding Low, Medium, High labels; add more numbered columns if needed |
| reference_transcript_path | Optional path to the complete, manually written English transcript of the same answer |
| facial_label, posture_label, audio_label | Optional separate modality-specific human labels, if judges actually rated those modalities independently |

Label aggregation is fixed in advance: the arithmetic mean of at least two
valid ratings becomes the continuous human score, unless an explicit agreed
confidence_rating is supplied. If no explicit confidence_label is supplied, the
class is Low for mean below 1.5, Medium for mean in [1.5, 2.5), and High for
mean at least 2.5. These are a declared label-aggregation convention, **not
new behavioral coaching thresholds**. Keep explicit human class labels when
available. Original class labels alone are not fabricated into continuous
ratings. Blank ratings are missing. If your original protocol defines
zero as unsure, add `--unsure-value 0`; otherwise zero is invalid on the
1–3 scale.

The program also accepts explicitly declared alternate scales with
`--rating-min` and `--rating-max`. Only use these for an ordered scale where
linear mapping to 1–3 has been justified in advance. Your confirmed scale is
already 1–3 and needs no conversion.

## 4. Establish an independent external test set

If your Pakistani student recordings were **not** used for training, feature
selection, threshold tuning, or model selection, you can use all of them as the
independent external test set. Otherwise, mark the exposed participants
`train` or `development`, and hold out entire previously unseen participants
as `test`. Never divide one student's frames, windows or clips across the
partitions. Test set results must not drive changes to the model or thresholds.

Optional: supply the anonymized IDs from the original training data (one ID
per line) via `--training-participants evaluation_data\training_ids.txt`.
This checks ID overlap when IDs are comparable; it cannot establish independence
from unknown original training speakers. Use `--confirm-independent-test` only
after confirming independence yourself.

Before running the pipeline, check problems:

```cmd
python -m modules.evaluation check --manifest evaluation_data\manifest.csv
```

This checks paths, original artifact/module files, Python package availability,
duplicate media, participant overlap between partitions, paired recording
structure, label counts and transcript counts. Fix all required missing files
or dependencies before proceeding. A missing optional saved audio model is
reported separately when using normal app settings.

## 5. Evaluate the app's current behavior (no experimental audio override)

```cmd
python -m modules.evaluation run --manifest evaluation_data\manifest.csv --output evaluation_outputs\pakistan_app --confirm-independent-test
```

Remove the last flag if independence is not established. By design, the
current app does not fuse a separately supplied audio file with visual
windows; that audio is analyzed independently. The deployed audio module may
withhold a confidence prediction due to its saved validation status. Reporting
an unavailable prediction is intentional — it is not a Low confidence result.

## 6. Evaluate the existing experimental audio regressor and synchronized fusion

The project's saved audio model metadata records failed held-out validation.
For **research evaluation only**, opt in explicitly:

```cmd
python -m modules.evaluation run --manifest evaluation_data\manifest.csv --output evaluation_outputs\pakistan_experimental_audio --allow-experimental-audio --confirm-independent-test
```

To test actual three-stream fusion using simultaneously recorded separate
audio, first manually verify matching start time and content (clap/visible
speech cues, end alignment), trim/align a copy offline if necessary, and mark
`sync_confirmed=yes` only for confirmed pairs. Duration similarity alone is not
proof of synchronization. Then run:

```cmd
python -m modules.evaluation run --manifest evaluation_data\manifest.csv --output evaluation_outputs\pakistan_synchronized --allow-experimental-audio --mux-synchronized-pairs --confirm-independent-test
```

The script checks the pair's durations are within 0.5 seconds, then combines
the existing compressed video track and the verified audio into a temporary
MKV with PCM audio via the existing FFmpeg dependency. It does not edit the
source recordings. It passes that synchronized copy to the same app predictor,
which still excludes unavailable or invalid streams. Report the normal-app and
experimental synchronized results separately; the second is a research
configuration, not a new validated production model. If your files cannot be
remuxed, use an independently verified aligned video containing the correct
soundtrack as media_path, leave audio_path blank, and document preprocessing.
Never mark genuinely different answers as paired.

A partial or failed recording is kept in the denominator for coverage where
appropriate. If interrupted, resume with **the same settings and output folder**:

```cmd
python -m modules.evaluation run --manifest evaluation_data\manifest.csv --output evaluation_outputs\pakistan_synchronized --allow-experimental-audio --mux-synchronized-pairs --confirm-independent-test --resume
```

Successful matching inference records are cached; failed ones are retried.
The pipeline hashes media files, model artifacts and inference code to avoid
reusing changed inputs or model configurations. Cached inference does not
depend on human confidence ratings, enabling transparent correction of a
labeling error without rerunning inference. Do not use this to tune on the test set.

## 7. Rater agreement and speech recognition

If the same judges rated all recordings and the numbered columns mean the
same judges throughout, add `--same-raters` to scoring. This provides
complete-case two-way random-effects absolute-agreement ICC(2,1) for the
interval-like numeric rating scale (report assumptions; do not use it if
these raters are not consistent). Otherwise the summary gives within-recording
pairwise agreement and mean absolute disagreement. Include agreement before
judging model performance.

To evaluate recognition of Pakistani-accented English, manually transcribe
the answer verbatim (including fillers, repetitions and nonstandard wording).
Save references as UTF-8 text and fill reference_transcript_path in the CSV.
The pipeline runs the same local app transcription on the chosen audio and
reports corpus Word Error Rate (WER = substitutions + deletions + insertions,
divided by reference words), including coverage. It ignores capitalization and
punctuation, not accent. Failed/truncated transcripts are reported separately,
not assigned a fake WER. WER is an ASR quality measure, not speaker confidence.
Consider analyzing failures, speech-rate and filler counts in recordings with
poor recognition; do not blame the learner for transcription errors.

## 8. Scientifically evaluate existing coaching rules

Confidence labels alone cannot establish which feedback is appropriate.
Use independent human annotations of **whether a specific behavioral coaching
goal is needed**, not ratings copied from the app's existing predictions.

```cmd
copy docs\evaluation_templates\coaching_annotations_example.csv evaluation_data\coaching_annotations.csv
```

Replace the examples after independent reviewers assess recordings. Resolve
multiple rater disagreements without viewing model feedback; it is acceptable
to use unsure (excluded) where evidence is insufficient. Annotate appropriate
negative examples as well as positive examples. Use one consolidated annotation
per answer/group.

| behavior_group | Reviewer instruction |
|---|---|
| pace | Is the pace distracting enough to warrant personalized feedback? |
| fillers | Do audible repetitive fillers interfere with clarity? |
| pauses | Do pauses interrupt the answer rather than helping thinking? |
| gaze | Does camera-facing behavior materially impede communication in this context? |
| head | Is repetitive head movement distracting, not simply natural expression? |
| body_motion | Does unnecessary upper-body movement interfere with the answer? |
| alignment | Would a comfortable posture or camera setup adjustment help? |
| voice | Would more comfortable or intentional emphasis improve clarity? |
| volume | Would a microphone or comfortable volume adjustment help? |

Do not penalize Pakistani accent, pronunciation differences, natural gestures,
accessibility needs, or culturally appropriate gaze. Use 1 for a needed coaching
goal, 0 for not needed, blank/unsure for insufficient evidence. Do not interpret
a lack of ground-truth annotation as a negative label.

Add the annotation flag to your run, or score existing cached predictions:

```cmd
python -m modules.evaluation score --manifest evaluation_data\manifest.csv --output evaluation_outputs\pakistan_synchronized --coaching-annotations evaluation_data\coaching_annotations.csv --same-raters --confirm-independent-test
```

Remove `--same-raters` if judges differ. The scoring stage compares the existing
user-visible coaching groups against those labels, excludes inapplicable groups
from scored denominators and reports coverage. This evaluates the existing
rules; it does **not** fit scientifically calibrated thresholds. If you later
calibrate raw thresholds, use the separate development set, and apply them
once to an untouched participant-disjoint test split. The descriptive feature
export can support that next step.

## 9. Read the results

| Output file | Content |
|---|---|
| summary.md | Readable evaluation summary with coverage |
| evaluation.json | Detailed metrics, fixed baselines, participant bootstrap intervals, per-class results, paired comparisons, rater agreement, ASR, coaching, artifact/config hashes |
| classification_summary.csv | Accuracy, balanced accuracy, macro F1 and confidence interval per model |
| confusion_matrices.csv | Long-format true/predicted counts |
| predictions.csv | One row per recorded answer with original human labels and model predictions |
| behavioral_measurements.csv | Session-level feature values and measurement window coverage |
| coaching_flags.csv | Predicted and human coaching labels, including absent predictions |
| coaching_summary.csv | Precision, recall, F1 and coverage by annotation group |
| asr_summary.csv | Per-recording word edit counts and WER |
| errors.csv | Failed/missing inference records |
| run_metadata.json | Reproducibility settings and model/code file hashes |
| inference/ | Private resumable per-recording cache, without raw recordings or transcript text |

Interpret the results as follows:

- Compare models on **the same eligible recordings** using paired comparisons;
  do not mistake higher accuracy on a small subset for better overall performance.
- The full multimodal score is only reported when all three streams are present.
  The app_fusion score includes the app's fallback behavior.
- The original facial task is binary; the app's Low/Medium split is heuristic.
  Report facial_binary_high separately alongside the three-class heuristic.
- Macro F1 gives equal weight to the declared classes; absent classes are
  explicit in the class support and confusion matrix. Fixed always-Medium and
  audio midpoint baselines are not fitted using the test set.
- Audio MAE/RMSE compare real 1–3 estimates to numeric mean ratings. A lack
  of a continuous prediction or valid numeric human rating is not zero.
- Bootstrap resamples participants, not windows; intervals are exploratory
  with small numbers of participants.
- Evidence of predictive accuracy on this cohort is not evidence of internal
  confidence, cross-accent fairness, universal coaching effectiveness or
  benefit from repeated coaching. An actual coaching intervention would
  require a distinct pre/post or controlled study with independent outcomes.

## 10. Save implementation, not recordings

```cmd
git status
git add .gitignore modules\evaluation docs\PAKISTANI_STUDENT_EVALUATION.md docs\evaluation_templates tests\test_pakistani_evaluation.py README.md
git diff --cached --stat
git commit -m "Add external Pakistani student dataset evaluation pipeline"
git push -u origin feature/pakistani-student-evaluation
```

Check the staged files before committing. Do not include identifiable student
data, raw videos, model prediction caches, private transcripts, or local report
files in Git. If you applied the full cumulative ZIP to an unmodified clone,
review and stage its other intended source changes as well.

**No actual student data or trained model binaries were available to execute
the real inference in the implementation workspace.** Synthetic tests verify
manifest handling, scale aggregation, model output extraction, missing-data
coverage, grouped uncertainty, WER, coaching scoring, and caching. The actual
external validation remains to be run on your computer using your own data.

## Protocol-specific paired evaluation (actual collection design)

For the actual two-minute baseline/five-minute interview design with three 1–3 overall
ratings, prefer the newer strict mode described in
[PAIRED_PAKISTANI_PROTOCOL.md](PAIRED_PAKISTANI_PROTOCOL.md). The general commands
above remain available for other study designs. The paired protocol adds exact
pair and rating checks, duration auditing, consensus patterns/Fleiss kappa,
and participant-level descriptive baseline/interview feature comparisons.
It does not fit new confidence or coaching thresholds.
