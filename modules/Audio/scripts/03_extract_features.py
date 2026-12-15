"""Milestone 3: extract interpretable audio features from the processed clips.

Run from the project root:
    python scripts/03_extract_features.py                  (Whisper used if available)
    python scripts/03_extract_features.py --whisper off    (acoustic features only)
    python scripts/03_extract_features.py --whisper on     (stop with an error if Whisper is unavailable)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from confidence_audio.features import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (for quick tests)")
    a = ap.parse_args()
    run(whisper=a.whisper, limit=a.limit)
