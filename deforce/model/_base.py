"""Shared cascade configuration, estimator scoring and persistence."""

import pickle
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from deforce.toolkit.metrics import (
    classification_metrics,
    get_all_classification_metrics,
    get_all_regression_metrics,
    regression_metrics,
)


def positive_int(name, value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def check_seed(seed):
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be None or an integer in [0, 2**32)")
    return int(seed)


def layout(hidden_size, act1_name):
    """Normalize scalar or per-layer parameters without changing sklearn constructor inputs."""
    widths = (hidden_size,) if np.isscalar(hidden_size) else hidden_size
    if not isinstance(widths, (tuple, list, np.ndarray)) or not len(widths):
        raise ValueError("hidden_size must contain at least one width")
    widths = tuple(positive_int("hidden_size", w) for w in widths)
    names = (act1_name,) * len(widths) if isinstance(act1_name, str) else act1_name
    if not isinstance(names, (list, tuple, np.ndarray)) or len(names) != len(widths):
        raise ValueError("act1_name must be one activation or one per hidden layer")
    return widths, tuple(names)


def class_activation(name, n_labels):
    """Choose the score transformation before the classifier's probability link."""
    name = str(name).lower().replace("_", "")
    if name in ("softmax", "logsoftmax", "none", "identity"):
        return "none"
    if name == "sigmoid":
        # For multiple classes, softmax(log(sigmoid(z))) normalizes sigmoid scores.
        return "none" if n_labels == 2 else "log_sigmoid"
    return name


def training_data(X, y, classification, *, require_two_classes=True):
    X, y = check_X_y(X, y, multi_output=True, y_numeric=not classification)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if classification:
        if y.ndim != 1:
            raise ValueError("Classification expects a single label per sample")
        check_classification_targets(y)
        if require_two_classes and len(np.unique(y)) < 2:
            raise ValueError("Classification requires at least two classes")
    return X, y


def _output_path(directory, filename):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path / filename


class Persistence:
    """Save training curves, predictions, metrics and trusted local models."""

    def save_training_loss(self, save_path="history", filename="loss.csv"):
        loss = self.loss_train
        frame = pd.DataFrame({"epoch": np.arange(1, len(loss) + 1), "loss": loss})
        frame.to_csv(_output_path(save_path, filename), index=False)

    def save_evaluation_metrics(
        self, y_true, y_pred, list_metrics=None, save_path="history", filename="metrics.csv"
    ):
        values = self.evaluate(y_true, y_pred, list_metrics)
        pd.DataFrame.from_dict(values, orient="index").T.to_csv(
            _output_path(save_path, filename), index=False
        )

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        pred = self.predict(X)
        columns = {}
        for prefix, values in (("y_true", y_true), ("y_pred", pred)):
            values = np.asarray(values).reshape(len(values), -1)
            for i, col in enumerate(values.T):
                columns[prefix if values.shape[1] == 1 else f"{prefix}_{i}"] = col
        pd.DataFrame(columns).to_csv(_output_path(save_path, filename), index=False)

    def save_model(self, save_path="history", filename="model.pkl"):
        path = _output_path(save_path, filename)
        if path.suffix != ".pkl":
            path = Path(str(path) + ".pkl")
        with path.open("wb") as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load_model(load_path="history", filename="model.pkl"):
        """Only load pickle files from a trusted source."""
        path = Path(load_path) / filename
        if path.suffix != ".pkl":
            path = Path(str(path) + ".pkl")
        with path.open("rb") as stream:
            return pickle.load(stream)


class EstimatorMethods(Persistence):
    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()
    _classification = False

    def _prepare_data(self, X, y):
        X, y = training_data(X, y, self._classification)
        # A failed refit must not pair old weights with new classes or a new scaler.
        self.__dict__.pop("network_", None)
        self.n_features_in_ = X.shape[1]
        if self._classification:
            self.classes_, y = np.unique(y, return_inverse=True)
            self.n_labels = len(self.classes_)
            self.is_binary = self.n_labels == 2
        return X, y

    def __sklearn_is_fitted__(self):
        return hasattr(self, "network_")

    def _features(self, X):
        check_is_fitted(self, "network_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return X

    @property
    def network(self):
        """The fitted network, also available as ``network_``."""
        return getattr(self, "network_", None)

    def predict(self, X, return_prob=False):
        """Predict responses or class labels. Set return_prob for class probabilities."""
        if self._classification:
            prob = self.predict_proba(X)
            return prob if return_prob else self.classes_[prob.argmax(axis=1)]
        return self._raw_output(self._features(X))

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Evaluate given predictions. Supply probabilities for score-based metrics."""
        if self._classification:
            metrics = ("AS", "RS") if list_metrics is None else list_metrics
            return classification_metrics(y_true, y_pred, metrics, getattr(self, "classes_", None))
        metrics = ("MSE", "MAE") if list_metrics is None else list_metrics
        return regression_metrics(y_true, y_pred, metrics, getattr(self, "n_features_in_", None))

    def scores(self, X, y, list_methods=None):
        """Calculate multiple metrics from one forward pass."""
        return self.evaluate(y, self.predict(X, return_prob=self._classification), list_methods)

    def score(self, X, y, method=None):
        """Return accuracy or R² by default, or a requested PerMetrics metric."""
        if method is None:
            method = "AS" if self._classification else "R2"
            return float(np.mean(self.scores(X, y, [method])[method]))
        return self.scores(X, y, [method])[method]
