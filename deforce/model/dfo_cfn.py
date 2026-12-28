"""Derivative-free cascade estimators."""

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from deforce.model.base_cfn_numpy import BaseDfoCfn
from deforce.toolkit.activators import softmax


class DfoCfnRegressor(BaseDfoCfn, RegressorMixin, BaseEstimator):
    """Optimize a NumPy cascade for single- or multi-output regression.

    hidden_size may be an integer or a sequence of layer widths. The output
    defaults to a linear response. Use fit(..., obj_weights=...) to weight targets.
    """


class DfoCfnClassifier(BaseDfoCfn, ClassifierMixin, BaseEstimator):
    """Optimize a NumPy cascade with class probabilities normalized per row.

    The output uses softmax, equivalent to a sigmoid of the difference of two
    logits for binary targets. The classifier preserves the original label values.
    """

    _classification = True

    def __init__(
        self,
        hidden_size=50,
        act1_name="tanh",
        act2_name="softmax",
        obj_name="CEL",
        optimizer="OriginalWOA",
        optimizer_paras=None,
        verbose=True,
        seed=None,
        mode="single",
        n_workers=None,
    ):
        super().__init__(
            hidden_size,
            act1_name,
            act2_name,
            obj_name,
            optimizer,
            optimizer_paras,
            verbose,
            seed,
            mode,
            n_workers,
        )

    def predict_proba(self, X):
        """Return probabilities in ``classes_`` order."""
        return softmax(self._raw_output(self._features(X)))
