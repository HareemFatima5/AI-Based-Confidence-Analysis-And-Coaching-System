"""Small helpers shared by several milestones (copied from the Milestone 1 logic)."""
import hashlib
import re
from pathlib import Path

import numpy as np

SPEAKER_GROUP_STATUS = "guess_from_filename_UNVERIFIED"


def md5_of_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guess_speaker_group(filename: str) -> str:
    """
    HEURISTIC ONLY. Filenames look like:
      audio__AlGore_20069469920.wav   -> 'AlGore'  (name_yearOffset)
      audio__BVGF-015.wav             -> 'BVGF'    (code-number)
      audio3__extra__B611-002.wav     -> 'B611'
    For the 'B611'-style codes we do not know if the code is one speaker or one
    recording session. Treating the code as the group is the SAFE choice
    (it can only make splits stricter, never leakier).
    """
    s = re.sub(r"^audio\d*__(extra__)?", "", filename)
    s = re.sub(r"\.wav$", "", s, flags=re.I)
    m = re.match(r"([A-Za-z]+)_\d{4}", s)  # name_year...
    if m:
        return m.group(1)
    return re.sub(r"-\d+$", "", s)  # code-number


def source_style_of(filename: str, speaker_group: str) -> str:
    """Same rule as Milestone 1: code-style names (B611-002) vs name-style names (AlGore_2006...)."""
    is_code = bool(re.match(r"^audio\d*__(extra__)?[A-Z]\w*-\d+\.wav$", filename)) and bool(
        re.match(r"^[A-Z]{1,4}\d{0,4}$", speaker_group)
    )
    return "code_style (e.g. B611-002)" if is_code else "name_style (e.g. AlGore_2006...)"


def icc_all(R: np.ndarray) -> dict:
    """
    Intraclass correlation for an (n_subjects x k_raters) matrix (Shrout & Fleiss forms).
      ICC(2,1): absolute agreement, one rater      (strict)
      ICC(2,k): absolute agreement, mean of k      (reliability of the average)
      ICC(3,1): consistency, one rater             (ignores rater bias)
    """
    n, k = R.shape
    grand = R.mean()
    ss_rows = k * np.sum((R.mean(axis=1) - grand) ** 2)
    ss_cols = n * np.sum((R.mean(axis=0) - grand) ** 2)
    ss_total = np.sum((R - grand) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc2k = (msr - mse) / (msr + (msc - mse) / n)
    icc31 = (msr - mse) / (msr + (k - 1) * mse)
    return {"ICC(2,1)": float(icc21), "ICC(2,k)": float(icc2k), "ICC(3,1)": float(icc31)}


def valid_ratings(df, rater_columns, unsure_value=0):
    """Rater scores with the 'not sure' value turned into NaN (missing). Labels in `df` are NOT changed."""
    sub = df[list(rater_columns)]
    return sub.where(sub != unsure_value)


def mean_valid_rating(df, rater_columns, min_valid=2, unsure_value=0):
    """Mean of the valid (1-3) ratings; NaN if fewer than `min_valid` raters gave a valid rating."""
    v = valid_ratings(df, rater_columns, unsure_value)
    m = v.mean(axis=1)
    m[v.notna().sum(axis=1) < min_valid] = np.nan
    return m


def probable_corpus_of(source_style: str) -> str:
    """The provider says the clips come from TED-LIUM and SEP-28k but gave no per-file list.
    Name-style filenames (AlGore_2006...) look like TED talks; code-style (B611-002) look like SEP-28k. INFERRED."""
    return "SEP-28k (inferred from filename style)" if source_style.startswith("code") else "TED-LIUM (inferred from filename style)"
