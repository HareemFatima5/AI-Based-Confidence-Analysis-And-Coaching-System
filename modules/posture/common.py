
import json
import os
import subprocess
import sys
import datetime

import numpy as np
import pandas as pd
import yaml


ROOT = os.path.dirname(os.path.abspath(__file__))


def load_config(path=None):
    if path is None:
        path = os.path.join(ROOT, "config.yaml")
    else:
        path = os.fspath(path)
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must contain a YAML dictionary.")

    return cfg


def resolve(cfg, *parts):
    if not parts:
        return ROOT

    path = os.fspath(parts[0])

    for part in parts[1:]:
        path = os.path.join(path, os.fspath(part))

    if os.path.isabs(path):
        return os.path.normpath(path)

    return os.path.normpath(os.path.join(ROOT, path))


def out_dir(cfg, sub=None):
    if "paths" not in cfg or "outputs" not in cfg["paths"]:
        raise KeyError("config.yaml must define paths.outputs.")

    path = resolve(cfg, cfg["paths"]["outputs"])

    if sub:
        path = os.path.join(path, os.fspath(sub))

    os.makedirs(path, exist_ok=True)
    return path


def model_dir(cfg):
    if "paths" not in cfg or "models" not in cfg["paths"]:
        raise KeyError("config.yaml must define paths.models.")

    path = resolve(cfg, cfg["paths"]["models"])
    os.makedirs(path, exist_ok=True)
    return path


def wrap_angle_90(a):
    a = np.asarray(a, dtype=float)
    return (a + 90.0) % 180.0 - 90.0


def load_confidetect(cfg, path=None):
    local = path or resolve(cfg, cfg["dataset_local"])

    if os.path.isfile(local):
        return pd.read_csv(local)

    dataset_url = cfg.get("dataset_url")

    if not dataset_url:
        raise ValueError(
            "The dataset is missing locally and dataset_url is not defined."
        )

    df = pd.read_csv(dataset_url)

    parent = os.path.dirname(local)
    if parent:
        os.makedirs(parent, exist_ok=True)

    df.to_csv(local, index=False)
    return df


def prepare_dataset(cfg, df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    df = df.copy()

    if cfg.get("wrap_head_tilt", True):
        if "head_tilt_angle" not in df.columns:
            raise KeyError(
                "Dataset is missing the required column: head_tilt_angle"
            )

        df["head_tilt_angle"] = wrap_angle_90(
            pd.to_numeric(
                df["head_tilt_angle"], errors="coerce"
            ).to_numpy()
        )

    return df


def git_commit():
    try:
        result = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return result.strip()
    except Exception:
        return "no-git"


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def write_run_info(cfg, folder, extra=None):
    import sklearn

    os.makedirs(folder, exist_ok=True)

    info = {
        "code_commit": git_commit(),
        "config_version": cfg.get("config_version", "unknown"),
        "module_version": cfg.get("module_version", "unknown"),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "seed": cfg.get("seed"),
    }

    if extra:
        info.update(extra)

    info = _json_safe(info)

    output_path = os.path.join(folder, "run_info.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, allow_nan=False)

    return info


def majority_baseline_pred(y):
    y = np.asarray(y)

    if y.size == 0:
        raise ValueError("Cannot calculate a majority baseline for empty labels.")

    if y.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")

    values, counts = np.unique(y, return_counts=True)
    majority = values[np.argmax(counts)]

    return np.full(len(y), majority, dtype=object)


def bootstrap_ci(metric_fn, y_true, y_pred, n_boot, ci, seed):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal lengths.")

    if len(y_true) == 0:
        raise ValueError("Cannot bootstrap empty data.")

    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")

    if not 0 < ci < 1:
        raise ValueError("ci must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        indices = rng.integers(0, n, n)
        values[i] = metric_fn(
            y_true[indices],
            y_pred[indices],
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("The metric function returned non-finite bootstrap values.")

    lower = (1 - ci) / 2 * 100
    upper = (1 + ci) / 2 * 100

    return (
        float(np.percentile(values, lower)),
        float(np.percentile(values, upper)),
    )


def blocked_folds(n, n_blocks):
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")

    if not isinstance(n_blocks, (int, np.integer)):
        raise ValueError("n_blocks must be an integer.")

    if n_blocks < 1 or n_blocks > n:
        raise ValueError("n_blocks must be between 1 and n.")

    edges = np.linspace(0, n, n_blocks + 1).astype(int)

    for i in range(n_blocks):
        test = np.arange(edges[i], edges[i + 1])

        train = np.concatenate([
            np.arange(0, edges[i]),
            np.arange(edges[i + 1], n),
        ])

        yield train, test


def cohens_kappa(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Both inputs must be one-dimensional.")

    if len(a) != len(b):
        raise ValueError("Both inputs must have equal lengths.")

    if len(a) == 0:
        raise ValueError("Cannot calculate Cohen's kappa for empty inputs.")

    if pd.isna(a).any() or pd.isna(b).any():
        raise ValueError("Inputs cannot contain missing labels.")

    labels = np.unique(np.concatenate([a, b]))

    observed_agreement = np.mean(a == b)

    expected_agreement = sum(
        np.mean(a == label) * np.mean(b == label)
        for label in labels
    )

    if expected_agreement == 1:
        return 1.0

    return float(
        (observed_agreement - expected_agreement)
        / (1 - expected_agreement)
    )
