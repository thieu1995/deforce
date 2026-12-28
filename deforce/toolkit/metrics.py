"""PerMetrics registries and consistent routing of labels and class scores."""

import numpy as np
from permetrics import ClassificationMetric, RegressionMetric

PROBABILITY_METRICS = frozenset(
    {"CEL", "BSL", "KLDL", "HGL", "ROC-AUC", "ROC", "AUC", "GINI", "APS", "TKAS", "ECE", "MCE"}
)
_PER_SAMPLE = {"RE", "RB", "AE", "SE", "SLE"}


def _directions(metric_class, excluded=()):
    return {
        key: info["type"]
        for key, info in metric_class.SUPPORT.items()
        if key not in excluded and info["type"] in ("min", "max")
    }


def get_all_regression_metrics():
    """Return regression objectives with a defined optimization direction."""
    return _directions(RegressionMetric, _PER_SAMPLE)


def get_all_classification_metrics():
    """Return classification objectives with a defined optimization direction."""
    return _directions(ClassificationMetric)


def regression_metrics(y, pred, metrics, n_features=None):
    evaluator = RegressionMetric(y, pred)
    result = {}
    for name in metrics:
        if name not in RegressionMetric.SUPPORT:
            raise ValueError(f"Unknown regression metric {name!r}")
        options = dict(metrics[name] or {}) if isinstance(metrics, dict) else {}
        if name in ("ACOD", "AR2", "RSE") and n_features is not None:
            options.setdefault("X_shape", (len(y), n_features))
        result[name] = getattr(evaluator, name)(**options)
    return result


def classification_metrics(y, pred, metrics, classes=None):
    """Align score columns with fitted classes and choose each metric's input."""
    y = np.asarray(y).reshape(-1)
    pred = np.asarray(pred)
    if classes is None:
        classes = np.unique(y)
    if pred.ndim == 2 and pred.shape[1] > 1:
        if pred.shape != (len(y), len(classes)):
            raise ValueError("Expected one probability column per class and one row per sample")
        labels = classes[pred.argmax(axis=1)]
    else:
        labels = pred.reshape(-1)
    result = {}
    for name in metrics:
        if name not in ClassificationMetric.SUPPORT:
            raise ValueError(f"Unknown classification metric {name!r}")
        options = dict(metrics[name] or {}) if isinstance(metrics, dict) else {}
        target = y
        if name in PROBABILITY_METRICS:
            values = pred
            if name in ("TKAS", "APS", "ECE", "MCE"):
                options.setdefault("labels", list(classes))
            elif name in ("CEL", "BSL", "KLDL") and pred.ndim == 2 and pred.shape[1] > 1:
                target = (y[:, None] == classes).astype(float)
        else:
            values = labels
            if len(classes) > 2:
                options.setdefault("average", "macro")
            elif len(classes) == 2:
                options.setdefault("pos_label", classes[1])
        evaluator = ClassificationMetric(target, values)
        # PerMetrics registers ROC-AUC but exposes the callable as AUC.
        result[name] = getattr(evaluator, "AUC" if name == "ROC-AUC" else name)(**options)
    return result


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test"):
    """Evaluate a list of metric names or a dict of per-metric options."""
    if not isinstance(metrics, (dict, list, tuple)):
        raise ValueError("metrics must be a sequence or dictionary")
    if problem == "regression":
        result = regression_metrics(y_true, y_pred, metrics)
    elif problem == "classification":
        result = classification_metrics(y_true, y_pred, metrics)
    else:
        raise ValueError("problem must be regression or classification")
    return {f"{key}_{testcase}": value for key, value in result.items()} if testcase else result
