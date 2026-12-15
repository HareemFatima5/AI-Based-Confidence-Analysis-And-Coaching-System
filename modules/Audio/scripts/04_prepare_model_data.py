"""Milestone 4: analyse features and build the model-ready table (data/processed/model_table.csv).

Run from the project root:   python scripts/04_prepare_model_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from confidence_audio.model_data import run  # noqa: E402

if __name__ == "__main__":
    run()
