r"""Milestone 7: predict from ONE new audio file (no training happens here).

Run from the project root:
    python scripts/07_predict_audio.py path\to\recording.wav
    python scripts/07_predict_audio.py path\to\recording.wav --allow-development-model
    python scripts/07_predict_audio.py path\to\recording.wav --whisper
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from confidence_audio.inference import predict_audio  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("audio_file")
    ap.add_argument("--allow-development-model", action="store_true")
    ap.add_argument("--whisper", choices=["auto", "on", "off"], default="auto")
    a = ap.parse_args()
    use_whisper = {"auto": None, "on": True, "off": False}[a.whisper]
    print(json.dumps(predict_audio(a.audio_file, allow_development_model=a.allow_development_model, use_whisper=use_whisper), indent=2))
