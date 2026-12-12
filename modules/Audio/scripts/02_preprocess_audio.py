"""Milestone 2: convert raw recordings to mono 16 kHz WAV and build the manifest.

Run from the project root:   python scripts/02_preprocess_audio.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from confidence_audio.preprocessing import run  # noqa: E402

if __name__ == "__main__":
    run()
