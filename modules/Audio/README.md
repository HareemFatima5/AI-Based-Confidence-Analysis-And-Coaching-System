# Audio module - AI-Based Confidence Analysis and Coaching System

Milestones 1-7 of the audio module, from dataset inspection to a reusable inference function.

## The data and its labels (confirmed by the dataset provider)
- 253 short speech clips from **TED-LIUM** and **SEP-28k**, with labels from three annotators.
- Each annotator gave **1 = low, 2 = medium, 3 = high confidence**, or **0 = "not sure"**.
- This pipeline treats **0 as MISSING**, not as the lowest confidence. The target is the mean of the valid (1-3) ratings, and a clip needs at least 2 valid ratings.
- The other 47 labelled rows have no audio because the provider shared only 253 clips (they cannot be recovered).
- The corpus of each clip is *inferred* from the filename style (name_year = TED-LIUM, code like B611-002 = SEP-28k). The provider gave no per-file list.
- SEP-28k audio comes from podcasts largely made of people who stutter. Dysfluency may influence the ratings. Do not use this system to judge a person's speech condition.

## Licence and citation (please follow the provider's terms)
- The clips and labels are for **non-commercial academic research (your final year project) only**. **Do not re-host or redistribute them.**
  Keep `data/` and the per-clip report files (e.g. `dataset_master_table.csv`, `test_predictions.csv`) out of any public repository (`.gitignore` does this).
- Cite the papers requested by the provider:
  1. Wynn, A., Wang, J., & Tan, X. (2025). Semi-supervised speech confidence detection using pseudo-labelling and Whisper embeddings. Lecture Notes in Computer Science, pp. 266-274. doi:10.1007/978-3-031-98465-5_34
  2. Wynn, A., & Wang, J. (2026). A semi-supervised framework for speech confidence detection using Whisper. arXiv:2605.12387. doi:10.48550/arXiv.2605.12387
- Cite the original corpora (the provider asked for this):
  - SEP-28k: C. Lea, V. Mitra, A. Joshi, S. Kajarekar, J. P. Bigham, "SEP-28k: A Dataset for Stuttering Event Detection From Podcasts With People Who Stutter", ICASSP 2021 (arXiv:2102.12394).
  - TED-LIUM: ask the provider which release was used. For release 3: F. Hernandez, V. Nguyen, S. Ghannay, N. Tomashenko, Y. Esteve, "TED-LIUM 3: twice as much data and corpus repartition for experiments on speaker adaptation", SPECOM 2018 (arXiv:1805.04699). Releases 1 and 2 have their own papers: take the exact reference from the corpus page. Check every reference yourself before submitting.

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
Runs Milestones 1-6, the tests and an inference smoke test, stops at the first problem, and prints OK / FAILED per step
(about 2-8 minutes). Options: `--whisper off`, `--from-step 4`, `--skip-tests`.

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

## Windows CMD: tests
    python -m pytest tests -q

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
