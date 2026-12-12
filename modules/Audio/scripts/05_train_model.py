"""Milestone 5: compare models with grouped cross-validation and save the best one (development run).

Run from the project root:   python scripts/05_train_model.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from confidence_audio.training import run  # noqa: E402

if __name__ == "__main__":
    run()
