
import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class XGBStr(BaseEstimator, ClassifierMixin):

    def __init__(
        self,
        device="cpu",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    ):
        self.device = device
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X, y):
        import xgboost as xgb

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional feature matrix.")

        if y.ndim != 1:
            raise ValueError("y must be a one-dimensional label array.")

        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")

        if len(y) == 0:
            raise ValueError("Cannot train XGBoost on an empty dataset.")

        if not np.isfinite(X).all():
            raise ValueError(
                "X contains NaN or infinite values. Impute or remove them before training."
            )

        self.classes_, encoded_y = np.unique(
            y,
            return_inverse=True
        )

        self.n_features_in_ = X.shape[1]

        self.single_class_ = len(self.classes_) == 1

        if self.single_class_:
            self.model_ = None
            self.class_prior_ = np.array([1.0])
            return self

        number_of_classes = len(self.classes_)

        counts = np.bincount(
            encoded_y,
            minlength=number_of_classes
        ).astype(float)

        sample_weights = (
            len(encoded_y)
            / (
                number_of_classes
                * np.maximum(counts, 1)
            )
        )[encoded_y]

        self.model_ = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            tree_method="hist",
            device=self.device,
            objective="multi:softprob",
            num_class=number_of_classes,
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=4
        )

        self.model_.fit(
            X,
            encoded_y,
            sample_weight=sample_weights
        )

        return self

    def predict_proba(self, X):
        check_is_fitted(self, ["classes_", "single_class_"])

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional feature matrix.")

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}."
            )

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")

        if self.single_class_:
            return np.ones((len(X), 1), dtype=float)

        return self.model_.predict_proba(X)

    def predict(self, X):
        probabilities = self.predict_proba(X)

        return self.classes_[probabilities.argmax(axis=1)]

    def to_cpu(self):
        check_is_fitted(self, ["classes_", "single_class_"])

        self.device = "cpu"

        if self.model_ is not None:
            self.model_.set_params(device="cpu")

        return self
