# ConfiCoach — paired Pakistani student evaluation (Windows CMD)

## What this update changes

For the confirmed protocol: **20 Pakistani students**, each with one relaxed
2-minute baseline and one 5-minute interview in the same sitting; four fixed
interview questions (about 75 s each); three independent human raters giving
one overall confidence rating 1 = Low, 2 = Medium, 3 = High per interview.
The baseline is never rated. If everyone completed the protocol, this is 40
recording sessions, 20 evaluated interviews, 60 independent human rating entries,
and approximately 140 minutes of media (not 80 independent question labels).

| Question | Construct | Fixed follow-up |
| --- | --- | --- |
| Tell me about yourself. | Ability | None |
| What is one of your strengths? | Ability | Can you give an example? |
| Tell me about a mistake you made. | Assurance | What did you learn from it? |
| Tell me about a time you worked with other people. | Willing engagement | What was your part? |

The model target remains human-perceived overall speaking confidence. These
constructs motivate the interview; no independent construct labels exist.
The software cannot verify that the interview conditions, timing, question
sequence or same-sitting collection were observed. Use the real media and report
deviations. Do not claim pressure caused changes: order, speaking task, interview
length and interviewer speech can also differ.

## Step 1 — protect main and update only your evaluation branch

Stop any running backend (Ctrl+C). In CMD:

```cmd
cd /d D:\Documents\ConfiCoach-Improved
git status
git switch feature/pakistani-student-evaluation
git pull --ff-only origin feature/pakistani-student-evaluation
git branch --show-current
```

If status is dirty, stop and inspect; do not force-switch/reset. The final command
must show feature/pakistani-student-evaluation. Extract the **protocol update
only ZIP** into this exact project root (the ZIP contains modules/, docs/, tests/
and README.md directly). Allow replacement of those matching tracked files.
Do not extract into main, dev, or into a nested folder. This update does not touch
frontend, main.py, schema.sql, saved models, or the original branch.

Inspect and run tests before committing:

```cmd
git status
.venv\Scripts\activate.bat
python -m unittest discover -s tests -p "test_*.py"
```

If your existing environment is named venv instead, use venv\Scripts\activate.bat.
If none exists, follow the original Windows run guide's compatible Python
environment setup and install the repository root requirements.txt. Do not change
model/package versions to hide an error. PostgreSQL, Ollama and React do not need
to be running for offline evaluation. Tests use synthetic inputs; a passing suite
does not establish real inference or model accuracy.

Commit only the update's named paths, NOT recordings, credentials, or outputs:

```cmd
git add README.md modules/evaluation/__main__.py modules/evaluation/prepare_manifest.py modules/evaluation/protocol.py
git add docs/PAIRED_PAKISTANI_PROTOCOL.md docs/PAKISTANI_STUDENT_EVALUATION.md docs/evaluation_templates/README.md docs/evaluation_templates/paired_protocol_manifest_20.csv tests/test_paired_interview_protocol.py
git diff --cached --stat
git commit -m "Align Pakistani evaluation with paired three-rater interview protocol"
git push origin feature/pakistani-student-evaluation
```

Review the branch name and staged paths before committing. Existing PR targeting
dev updates when you push. No merge into main is required. The new code also
retains the old general mode.

## Step 2 — organize private media

Make private working copies of the original recordings into a directory outside
the repository; retain original copies securely. Name folders with anonymous
participant IDs, not CMS IDs or names. An example folder layout:

```text
D:\Documents\Pakistani Dataset\
  P001\
    baseline.mp4
    baseline.wav
    interview.mp4
    interview.wav
  P002\
    ...
  P020\
    ...
```

The generator accepts other supported video/audio extensions, but file stems
must be exactly baseline or interview. Provide one video per part; separate
audio is optional if the video's soundtrack suffices. Do not duplicate a pair
as two rows. Do not guess synchronization: mark yes only after checking start
time/content and compatible durations. If the interview includes the interviewer
speaking in the audio, the existing extractor may measure both speakers; use the
participant-only recording if you genuinely have one, otherwise report this
limitation. Do not silently edit away interviewer audio, crop questions, or
treat the four prompts as separate labeled recordings.

## Step 3 — generate your manifest (recommended)

From the project root, with the evaluation branch checked out:

```cmd
python -m modules.evaluation.prepare_manifest --protocol paired-interview --root "D:\Documents\Pakistani Dataset" --output evaluation_data\manifest.csv
```

Replace the dataset root with the actual folder. The generator requires P-number
folders and exactly one baseline/interview video per student, refuses unclear files
or overwrites, derives P001_A/P001_B and links the interview to its own baseline.
For 20 complete participants the result should be 40 rows. If you already have a
manifest, back it up and generate a different filename rather than overwriting it.

Alternative (not both): copy the unlabeled 40-row
docs/evaluation_templates/paired_protocol_manifest_20.csv to
evaluation_data/manifest.csv, edit the paths manually, and use one row for
each part. Relative paths are resolved from the CSV location; absolute Windows
paths also work. Remove audio_path if a separate file does not exist.

## Step 4 — add three ratings to interview rows

Open evaluation_data/manifest.csv in Excel. Preserve the headers and IDs; save CSV
UTF-8. Fill rater_1, rater_2, rater_3 only on the interview rows using 1, 2, or 3.
Every baseline row remains unrated. Do NOT enter confidence_label,
confidence_rating, facial_label, posture_label or audio_label: the protocol
derives the overall label from the mean. Keep identity of rater 1/2/3 consistent
across all students if they are the same judges.

Example (fictional values):

| recording_id | participant_id | context | baseline_id | rater_1 | rater_2 | rater_3 |
| --- | --- | --- | --- | --- | --- | --- |
| P001_A | P001 | baseline | | | | |
| P001_B | P001 | interview | P001_A | 2 | 3 | 3 |

The mean is 2.67 and the derived class is High. Low is mean < 1.5; Medium is
1.5 to below 2.5; High is at least 2.5. These are predeclared aggregation
conventions, not learned confidence thresholds. Retain raw ratings for agreement.
The strict protocol rejects missing, fractional, or out-of-range ratings and
rated baselines. Do not fabricate missing votes; complete the annotation, or
predeclare and document exclusion (keep the excluded records privately). You can
use general mode to explore incomplete data, but it is not the strict protocol.

Use test for students whose media were never used for training, selecting models
or calibrating thresholds. Otherwise put exposed students in development/train;
keep both recordings in the same split. --expected-participants counts the
selected split, so adjust the count to the actually held-out participants.

## Step 5 — check the data and original model files

```cmd
python -m modules.evaluation check --protocol paired-interview --expected-participants 20 --manifest evaluation_data\manifest.csv
```

Expected: 40 recordings, 20 participant pairs, 20 rated interviews, 20 baselines,
60 ratings, no leaked participant IDs, no duplicate media. Inspect
paired_protocol.duration_audit for video/audio recorded duration vs the planned
120 and 300 seconds; container duration metadata can be missing. The code does
not assume exact duration or automatically exclude/trim a video. Check that model
preflight has no missing_required_files or missing_python_modules. Optional audio
artifacts may be missing when experimental audio is disabled, but the research-only
audio run needs them. Restore legitimate original model artifacts or install
compatible dependencies if needed. Do not create dummy joblib files.

## Step 6 — run current app evaluation (primary experiment)

```cmd
python -m modules.evaluation run --protocol paired-interview --expected-participants 20 --manifest evaluation_data\manifest.csv --output evaluation_outputs\pakistan_paired_app --same-raters --confirm-independent-test
```

Use --same-raters only if the same three raters consistently rated every interview;
otherwise omit it (Fleiss kappa remains available for complete votes). Use
--confirm-independent-test only if none of the selected students/recordings was
used in training or tuning; omit it if unsure. Adjust expected-participants and
--split if applicable. Baselines are processed first, then interviews with their
own linked measurements. Only interviews enter predictive metrics. This may take
a long time on a CPU: 140 minutes of source media, overlapping inference windows,
and first-time Whisper downloads. No backend, frontend, DB or Ollama is required.

Current app mode preserves independently uploaded audio's separate timeline;
experimental audio scores default to disabled. Missing predictions are not Low.
To resume after interruption, repeat the SAME command adding --resume; matching
successful cached results are reused and failed items retried. Use a new output
folder if inference settings change. See errors.csv for failed recordings.

## Step 7 — optional research-only experimental audio and synchronized fusion

The original saved audio model failed its previous held-out validation; this
experiment is not production-ready. Only mark sync_confirmed=yes on every
paired row after manually verifying that the audio/video track is the same
recording with aligned beginnings and content. The mux duration check defaults to
0.5 seconds. Separate audio may be from another microphone; duration similarity
alone is not proof of sync or speaker isolation. If sync is uncertain, skip mux,
or evaluate experimental audio alone with --allow-experimental-audio and a fresh
output directory (separate audio is not fused).

```cmd
python -m modules.evaluation run --protocol paired-interview --expected-participants 20 --manifest evaluation_data\manifest.csv --output evaluation_outputs\pakistan_paired_sync --allow-experimental-audio --mux-synchronized-pairs --same-raters --confirm-independent-test
```

The two optional attestation flags follow the same rules as Step 6. Keep this
research condition separate from primary app evaluation; no changes to the app.

## Step 8 — read results and report them correctly

```cmd
explorer evaluation_outputs\pakistan_paired_app
```

- summary.md / evaluation.json: coverage, class metrics, fixed baseline,
  participant-cluster bootstrap uncertainty, rater agreement and limitations.
- classification_summary.csv / confusion_matrices.csv: report accuracy,
  macro-F1, balanced accuracy and class counts on eligible rated interviews.
- predictions.csv: one row per full interview; no baseline labels or 4x duplication.
- protocol_recordings.csv: both recordings per participant, actual duration
  metadata, planned durations and signed differences, sync flag.
- protocol_rater_consensus.csv: all three raw ratings, mean, class, and whether
  all three agree / only two agree / all differ.
- paired_behavioral_changes.csv: each student's baseline and interview values,
  window coverage, signed interview-minus-baseline change; 15 features x 20
  students = 300 rows with missing/invalid values preserved as unavailable.
- paired_behavioral_summary.csv: per-measurement counts and coverage, median
  paired change, descriptive 95% participant bootstrap interval, direction counts.
- behavioral_measurements.csv / coaching_flags.csv / errors.csv: existing
  descriptive feature and coaching flags, failure details.
- coaching_summary.csv needs independent behavior-specific human annotations;
  asr_summary.csv needs full manual reference transcripts. Overall confidence
  labels alone cannot validate coaching cutoffs or construct-specific predictions.

The paired behavior calculation reuses the existing app comparison: matching
measurement version, at least 3 usable baseline windows and >=50% coverage in
both recordings. No impossible values are replaced by zero; report coverage.
Report five-minute interview predictions as a preliminary external evaluation
with 20 independent students, not 80 independent questions or 40 rated sessions.
Fleiss kappa and optional ICC help describe agreement, not prediction accuracy.
No new model training or scientifically validated cutoff is performed herein.
If you use this dataset to tune thresholds, reserve genuinely unseen students
or collect future external data for independent evaluation; do not tune and test
on all the same students.

Privacy: .gitignore already excludes evaluation_data/ and evaluation_outputs/
on the evaluation branch; they may appear untracked on the app/dev branch.
Keep originals and copies outside GitHub, with consent and controlled access.
