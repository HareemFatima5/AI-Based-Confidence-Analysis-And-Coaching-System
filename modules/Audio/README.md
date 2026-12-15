# Audio module - AI-Based Confidence Analysis and Coaching System

Milestones 1-7 of the audio module, from dataset inspection to a reusable inference function.

## The data and its labels (confirmed by the dataset provider)
- 253 short speech clips from **TED-LIUM** and **SEP-28k**, with labels from three annotators.
- Each annotator gave **1 = low, 2 = medium, 3 = high confidence**, or **0 = "not sure"**.
- This pipeline treats **0 as MISSING**, not as the lowest confidence. The target is the mean of the valid (1-3) ratings, and a clip needs at least 2 valid ratings.
- The other 47 labelled rows have no audio because the provider shared only 253 clips (they cannot be recovered).
- The corpus of each clip is *inferred* from the filename style (name_year = TED-LIUM, code like B611-002 = SEP-28k). The provider gave no per-file list.
- SEP-28k audio comes from podcasts largely made of people who stutter. Dysfluency may influence the ratings. Do not use this system to judge a person's speech condition.


## Results summary (Google Colab run on the 253 clips, with Whisper on CPU)
- Rater agreement (245 clips where all three raters gave 1-3): ICC(2,1) = 0.41 for one rater, ICC(2,k) = 0.68 for the average of three.
- Best model: gradient boosting on 12 features (pitch, loudness, pauses, speech rate, fillers). Grouped cross-validation MAE 0.303, against 0.353 for the mean baseline and 0.325 for a "recording source only" baseline.
- Held-out test (52 clips, split by guessed speaker group): model MAE 0.343, mean baseline 0.361, recording-source-only baseline 0.299.
  The 95% interval of the difference to the mean baseline includes 0. Final model status: `failed_test_evaluation`.
- Conclusion: the saved model is a demonstration of the pipeline, **not a validated confidence predictor**. The most reliable single link with the ratings is pitch variation (`f0_std_semitones`).

## Known limitations and deviations from the approved proposal
- The proposal's own recordings and its two-rater 1-5 protocol were **not** used. The provider's TED-LIUM / SEP-28k clips (labels 1-3, 0 = "not sure" treated as missing) were used as a development dataset.
- The manual check of Whisper's filler counts against human counts was **not** done, so `fillers_per_min` and `speech_rate_wpm` are not validated.
- Speaker groups and the corpus of each clip are inferred from filenames (unverified). Whisper is set to English.
- Change-from-baseline features and coaching exercises are not part of this module yet.
- Small data (253 short clips); only 11 test clips come from one group of the second recording source.

## Folder layout
    config.py                      all settings (paths, thresholds, label rules)
    src/confidence_audio/          reusable code: utils, preprocessing, features, model_data, training, evaluation, inference
    scripts/01..07_*.py            one command-line script per milestone
    notebooks/00_all_milestones.ipynb   EVERYTHING (M1-M7) in one self-contained notebook
    notebooks/01..07_*.ipynb       one notebook per milestone
    data/raw/audioFiles_with_ids/  YOUR dataset (WAV files + 2 CSVs). Never modified.
    data/processed/                manifest.csv, features.csv, model_table.csv, audio_16k_mono/
    models/                        audio_model.joblib, model_config.json
    reports/                       dataset_inspection, preprocessing, features, evaluation

## Windows CMD: setup (run inside the confidence_audio folder)
    python -m venv .venv
    .venv\Scripts\activate.bat
    pip install -r requirements.txt
    REM optional, for filler words / words per minute (needs internet to download the Whisper model):
    pip install -r requirements-whisper.txt

## Windows CMD: one command for everything (recommended)
    python scripts\run_all.py
Runs Milestones 1-6 and an inference smoke test, stops at the first problem, and prints OK / FAILED per step
(about 2-8 minutes). Options: `--whisper off`, `--from-step 4`.

## Tested environment
Verified in a brand-new Python 3.12 virtual environment created from `requirements.txt` (Linux).
The exact versions are in `requirements-tested.txt`. Newer library versions changed the cross-validation numbers by at most 0.002 MAE and did not change any conclusion.
Not tested: Windows, other Python versions, Google Colab.

## Windows CMD: run the milestones one by one
    python scripts\01_inspect_dataset.py
    python scripts\02_preprocess_audio.py
    python scripts\03_extract_features.py            (add  --whisper off  to skip Whisper)
    python scripts\04_prepare_model_data.py
    python scripts\05_train_model.py
    python scripts\06_evaluate_model.py
    python scripts\07_predict_audio.py data\raw\audioFiles_with_ids\audio__AlGore_20069469920.wav
    python scripts\07_predict_audio.py <file.wav> --allow-development-model
    REM Whisper is used automatically when the saved model needs speech-rate / filler features (pip install faster-whisper)

## Windows CMD: check Whisper's filler counts against your own counting (proposal requirement)
    python scripts\check_fillers.py --make-sheet      (writes a blind sheet + key into reports\features\filler_check\)
    REM listen to the 20 clips, fill in manual_filler_count (see README_filler_check.txt), then:
    python scripts\check_fillers.py --compare

## Windows CMD: notebooks
    jupyter notebook notebooks\00_all_milestones.ipynb
Then choose Kernel > Restart & Run All (about 5-10 minutes).

## Google Colab
Put these cells at the very top of `00_all_milestones.ipynb`, run them, then choose Runtime > Run all.

    from google.colab import files
    import zipfile, os, shutil
    uploaded = files.upload()                      # choose your dataset zip (any file name)
    zip_name = next(iter(uploaded))
    os.makedirs("/content/confidence_audio/data/raw", exist_ok=True)
    with zipfile.ZipFile(zip_name) as z:
        z.extractall("/content/confidence_audio/data/raw")
    shutil.rmtree("/content/confidence_audio/data/raw/__MACOSX", ignore_errors=True)
    %cd /content/confidence_audio

Optional (filler words and words per minute): in another cell run `%pip install faster-whisper`, restart the session, run the cells above again, then Run all.
Whisper runs on the CPU by default (works with or without a GPU). After the run, check `reports/features/feature_validation.json`:
`whisper_files_transcribed` should be 253. If it is 0, `whisper_first_error` shows the real reason.
Colab deletes files when the session ends: download `reports/`, `models/` and `data/processed/*.csv` (zip them) before you leave.
To use the scripts or the per-milestone notebooks on Colab, upload the whole project folder instead, then run `%cd /content/confidence_audio` and `!python scripts/run_all.py`.
