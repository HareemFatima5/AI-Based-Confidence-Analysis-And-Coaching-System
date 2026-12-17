
import os

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline

from common import (
    load_config,
    load_confidetect,
    prepare_dataset,
    out_dir,
    write_run_info,
    bootstrap_ci,
    blocked_folds,
)


def main():
    cfg = load_config()
    df = prepare_dataset(cfg, load_confidetect(cfg))

    output_dir = out_dir(cfg, "model_comparison")
    target = cfg["target"]
    e1 = cfg["e1"]

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is missing.")

    if df.empty or df[target].isna().any():
        raise ValueError("Dataset is empty or target contains missing labels.")

    y_raw = df[target].to_numpy()
    classes = sorted(np.unique(y_raw).tolist())
    class_to_index = {
        label: index for index, label in enumerate(classes)
    }
    y = np.array([class_to_index[label] for label in y_raw], dtype=int)

    if len(classes) < 2:
        raise ValueError("At least two target classes are required.")

    n_folds = int(e1["n_blocks"])
    n_bootstrap = int(e1["n_bootstrap"])
    ci = float(e1["ci"])

    if n_folds < 2 or n_folds > len(y):
        raise ValueError("Invalid number of blocked CV folds.")

    if n_bootstrap < 1 or not 0 < ci < 1:
        raise ValueError("Invalid bootstrap settings.")

    try:
        import torch
        has_torch = True
        cuda = bool(torch.cuda.is_available())
    except Exception:
        torch = None
        has_torch = False
        cuda = False

    try:
        import xgboost as xgb
        has_xgb = True
    except Exception:
        xgb = None
        has_xgb = False

    xgb_cuda = False

    if has_xgb and cuda:
        try:
            xgb_cuda = bool(
                xgb.build_info().get("USE_CUDA", False)
            )
        except Exception:
            xgb_cuda = False

    print(
        "torch:", has_torch,
        "CUDA:", cuda,
        "XGBoost:", has_xgb,
        "XGBoost CUDA:", xgb_cuda,
    )

    def macro_f1(y_true, y_pred):
        return float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                labels=list(range(len(classes))),
                zero_division=0,
            )
        )

    def validate_fold_classes(y_train, fold_number):
        present = np.unique(y_train)

        if len(present) < 2:
            raise ValueError(
                f"Fold {fold_number} has fewer than two training classes."
            )

        missing = sorted(
            set(range(len(classes))) - set(present.tolist())
        )

        if missing:
            print(
                f"Warning: fold {fold_number} is missing training classes: "
                f"{[classes[i] for i in missing]}"
            )

    class RF:
        name = "random_forest"

        def fit_predict(self, X_train, y_train, X_test):
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=int(e1["rf_trees"]),
                        min_samples_leaf=int(e1["rf_min_samples_leaf"]),
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=int(cfg["seed"]),
                    ),
                ),
            ])

            model.fit(X_train, y_train)
            return model.predict(X_test)

    class XGB:
        name = "xgboost"

        def fit_predict(self, X_train, y_train, X_test):
            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(X_train)
            X_test = imputer.transform(X_test)

            present_classes = np.unique(y_train)
            local_y = np.searchsorted(present_classes, y_train)

            counts = np.bincount(
                local_y,
                minlength=len(present_classes),
            ).astype(float)

            weights = (
                len(local_y)
                / (len(present_classes) * counts)
            )

            sample_weights = weights[local_y]

            model = xgb.XGBClassifier(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                tree_method="hist",
                device="cuda" if xgb_cuda else "cpu",
                random_state=int(cfg["seed"]),
                objective=(
                    "binary:logistic"
                    if len(present_classes) == 2
                    else "multi:softprob"
                ),
                num_class=(
                    len(present_classes)
                    if len(present_classes) > 2
                    else None
                ),
                eval_metric="mlogloss",
            )

            model.fit(
                X_train,
                local_y,
                sample_weight=sample_weights,
            )

            local_predictions = model.predict(X_test).astype(int)

            return present_classes[local_predictions]

    class MLP:
        name = "mlp_torch"

        def fit_predict(self, X_train, y_train, X_test):
            torch.manual_seed(int(cfg["seed"]))

            if cuda:
                torch.cuda.manual_seed_all(int(cfg["seed"]))

            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(X_train)
            X_test = imputer.transform(X_test)

            mean = X_train.mean(axis=0)
            std = X_train.std(axis=0)
            std[std < 1e-8] = 1.0

            X_train = (X_train - mean) / std
            X_test = (X_test - mean) / std

            device = torch.device("cuda" if cuda else "cpu")

            X_tensor = torch.tensor(
                X_train, dtype=torch.float32, device=device
            )
            y_tensor = torch.tensor(
                y_train, dtype=torch.long, device=device
            )
            test_tensor = torch.tensor(
                X_test, dtype=torch.float32, device=device
            )

            counts = np.bincount(
                y_train,
                minlength=len(classes),
            ).astype(float)

            weights = np.zeros(len(classes), dtype=float)
            present = counts > 0
            weights[present] = (
                len(y_train) / (np.sum(present) * counts[present])
            )

            class_weights = torch.tensor(
                weights, dtype=torch.float32, device=device
            )

            network = torch.nn.Sequential(
                torch.nn.Linear(X_tensor.shape[1], 128),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(128, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, len(classes)),
            ).to(device)

            optimizer = torch.optim.AdamW(
                network.parameters(),
                lr=2e-3,
                weight_decay=1e-4,
            )

            loss_function = torch.nn.CrossEntropyLoss(
                weight=class_weights
            )

            n = X_tensor.shape[0]
            generator = torch.Generator(
                device="cpu"
            ).manual_seed(int(cfg["seed"]))

            for _ in range(80):
                network.train()

                permutation = torch.randperm(
                    n, generator=generator
                ).to(device)

                for start in range(0, n, 256):
                    indices = permutation[start:start + 256]

                    optimizer.zero_grad()

                    loss = loss_function(
                        network(X_tensor[indices]),
                        y_tensor[indices],
                    )

                    loss.backward()
                    optimizer.step()

            network.eval()

            with torch.no_grad():
                predictions = network(test_tensor).argmax(dim=1)

            return predictions.cpu().numpy()

    models = [RF()]

    if has_xgb:
        models.append(XGB())

    if has_torch:
        models.append(MLP())

    feature_set_names = ["upper_body", "no_hip", "full"]
    rows = []
    folds = list(blocked_folds(len(y), n_folds))

    for set_name in feature_set_names:
        if set_name not in cfg["feature_sets"]:
            raise ValueError(f"Missing feature set: {set_name}")

        columns = cfg["feature_sets"][set_name]

        if not columns:
            raise ValueError(f"Feature set '{set_name}' is empty.")

        missing_columns = [
            column for column in columns if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing features for {set_name}: {missing_columns}"
            )

        X_df = df[columns].apply(pd.to_numeric, errors="coerce")
        X_df = X_df.replace([np.inf, -np.inf], np.nan)

        if X_df.isna().all(axis=0).any():
            unusable = X_df.columns[X_df.isna().all(axis=0)].tolist()
            raise ValueError(
                f"Entirely missing features in {set_name}: {unusable}"
            )

        X = X_df.to_numpy(dtype=float)

        for model in models:
            predictions = np.full(len(y), -1, dtype=int)

            for fold_number, (train_idx, test_idx) in enumerate(
                folds, start=1
            ):
                y_train = y[train_idx]
                validate_fold_classes(y_train, fold_number)

                fold_predictions = model.fit_predict(
                    X[train_idx],
                    y_train,
                    X[test_idx],
                )

                predictions[test_idx] = np.asarray(
                    fold_predictions, dtype=int
                )

            if np.any(predictions < 0):
                raise RuntimeError(
                    f"{model.name} did not predict every row."
                )

            score = macro_f1(y, predictions)

            low, high = bootstrap_ci(
                macro_f1,
                y,
                predictions,
                n_bootstrap,
                ci,
                cfg["seed"],
            )

            balanced_acc = float(
                balanced_accuracy_score(y, predictions)
            )

            device_name = (
                "cuda"
                if (
                    (model.name == "mlp_torch" and cuda)
                    or (model.name == "xgboost" and xgb_cuda)
                )
                else "cpu"
            )

            rows.append({
                "feature_set": set_name,
                "model": model.name,
                "device": device_name,
                "macro_f1": score,
                "ci_low": low,
                "ci_high": high,
                "balanced_accuracy": balanced_acc,
                "cv": "blocked",
                "n_folds": n_folds,
                "status": "feasibility only",
            })

            print(
                f"{set_name:10s} {model.name:14s} "
                f"{score:.3f} ({low:.3f} to {high:.3f})"
            )

    results = pd.DataFrame(rows)

    results.to_csv(
        os.path.join(
            output_dir,
            "model_comparison_confidetect.csv",
        ),
        index=False,
    )

    write_run_info(
        cfg,
        output_dir,
        {
            "script": "05_compare_models_gpu.py",
            "cuda": cuda,
            "xgboost_cuda": xgb_cuda,
            "models": [model.name for model in models],
            "evaluation_method": "blocked_row_level_cross_validation",
            "participant_independent": False,
        },
    )

    print("\nModel comparison:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
