from collections import Counter
import numpy as np

CLASSES = ["Low", "Neutral", "Confident"]
SYNONYMS = {
    "low": "Low", "l": "Low", "1": "Low",
    "neutral": "Neutral", "medium": "Neutral", "mid": "Neutral", "n": "Neutral", "2": "Neutral",
    "confident": "Confident", "high": "Confident", "c": "Confident", "3": "Confident",
    "unusable": "Unusable", "u": "Unusable",
}


def normalize_label(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("", "nan", "none"):
        return None
    if s not in SYNONYMS:
        raise ValueError(f"unknown label '{x}'")
    return SYNONYMS[s]


def final_label(labels):
    labels = [normalize_label(l) for l in labels]
    labels = [l for l in labels if l is not None]
    if not labels:
        return None, "no_labels"
    c = Counter(labels)
    top, n = c.most_common(1)[0]
    if n >= 2:
        return top, "unanimous" if n == len(labels) and len(labels) >= 3 else "majority"
    return "Neutral", "all_differ"


def icc_two_way(matrix):
    y = np.asarray(matrix, dtype=float)
    n, k = y.shape
    if n < 3 or k < 2:
        return {"icc_single": float("nan"), "icc_average": float("nan"), "n_subjects": int(n), "n_raters": int(k)}
    grand = y.mean()
    rows = y.mean(axis=1)
    cols = y.mean(axis=0)
    msr = k * np.sum((rows - grand) ** 2) / (n - 1)
    msc = n * np.sum((cols - grand) ** 2) / (k - 1)
    sse = np.sum((y - rows[:, None] - cols[None, :] + grand) ** 2)
    mse = sse / ((n - 1) * (k - 1))
    d1 = msr + (k - 1) * mse + k * (msc - mse) / n
    d2 = msr + (msc - mse) / n
    single = (msr - mse) / d1 if d1 > 0 else float("nan")
    avg = (msr - mse) / d2 if d2 > 0 else float("nan")
    return {"icc_single": float(single), "icc_average": float(avg), "n_subjects": int(n), "n_raters": int(k)}


def pairwise_agreement(rows):
    eq = 0
    tot = 0
    for labs in rows:
        labs = [l for l in labs if l is not None]
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                tot += 1
                eq += labs[i] == labs[j]
    return eq / tot if tot else float("nan")
