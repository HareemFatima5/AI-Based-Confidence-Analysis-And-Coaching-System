r"""Run every milestone script in order, then (if a tests folder exists) the tests, and one inference smoke test.
Stops at the first failure and prints the end of its output.

Run from the project root:
    python scripts\run_all.py                 (everything; about 5-8 minutes)
    python scripts\run_all.py --whisper off   (skip Whisper)
    python scripts\run_all.py --from-step 4   (start at Milestone 4)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [("M1 dataset inspection", "01_inspect_dataset.py"), ("M2 preprocessing", "02_preprocess_audio.py"),
         ("M3 feature extraction", "03_extract_features.py"), ("M4 feature analysis + model data", "04_prepare_model_data.py"),
         ("M5 model training", "05_train_model.py"), ("M6 model evaluation", "06_evaluate_model.py")]


def run(cmd, label):
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    ok = p.returncode == 0
    print(f"[{'OK' if ok else 'FAILED':6s}] {label:38s} {time.time() - t:6.1f} s")
    if not ok:
        print("\n".join((p.stdout + p.stderr).splitlines()[-25:]))
    return ok, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--from-step", type=int, default=1)
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    for i, (label, script) in enumerate(STEPS, 1):
        if i < a.from_step:
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / script)] + (["--whisper", a.whisper] if script.startswith("03") else [])
        if not run(cmd, label)[0]:
            sys.exit(1)
    if not a.skip_tests and (ROOT / "tests").exists() and not run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], "tests (pytest)")[0]:
        sys.exit(1)
    clips = sorted((ROOT / "data" / "processed" / "audio_16k_mono").glob("*.wav"))
    ok, p = run([sys.executable, str(ROOT / "scripts" / "07_predict_audio.py"), str(clips[0])], "M7 inference smoke test") if clips else (False, None)
    if ok:
        res = json.loads(p.stdout)
        print(f"        inference status = {res['status']}; features returned = {len(res['features'])}; warnings = {len(res['warnings'])}")
    else:
        sys.exit(1)
    cfg_path = ROOT / "models" / "model_config.json"
    if cfg_path.exists():
        print("Model status:", json.loads(cfg_path.read_text())["validity"]["status"])
    print("All steps finished.")


if __name__ == "__main__":
    main()
