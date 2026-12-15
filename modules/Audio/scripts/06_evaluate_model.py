"""Milestone 6: evaluate the saved model on the held-out test split.

Run from the project root:   python scripts/06_evaluate_model.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from confidence_audio.evaluation import run  # noqa: E402

if __name__ == "__main__":
    run()
