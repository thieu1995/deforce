"""Scikit-learn estimators trained with torch.optim."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from torch import nn
from torch.nn import functional as F

from deforce.model.base_cfn_torch import BaseCfnTorch


class CfnRegressor(BaseCfnTorch, RegressorMixin, BaseEstimator):
    """Fit one or several continuous responses with a cascade network.

    Pass an integer or a sequence of widths to hidden_size. A single act1_name
    is shared across hidden layers. A sequence selects one activation per layer.
    The default output is linear. transformer, when supplied, is cloned per fit.
    """

    SUPPORTED_LOSSES = {"MSE": nn.MSELoss, "MAE": nn.L1Loss, "Huber": nn.HuberLoss}

    def _training_targets(self, y):
        outputs = 1 if y.ndim == 1 else y.shape[1]
        return (
            outputs,
            self.act2_name,
            torch.tensor(np.ascontiguousarray(y.reshape(-1, outputs)), dtype=torch.float32),
        )

    @staticmethod
    def _loss(criterion, output, targets):
        return criterion(output, targets)


class CfnClassifier(BaseCfnTorch, ClassifierMixin, BaseEstimator):
    """Fit class logits using cross entropy, negative log likelihood or binary BCE.

    Softmax and log-softmax are applied at loss or prediction time. The legacy
    sigmoid setting uses the logistic link for binary classification.
    """

    _classification = True
    SUPPORTED_LOSSES = {
        "NLLL": nn.NLLLoss,
        "CEL": nn.CrossEntropyLoss,
        "BCEL": nn.BCELoss,
        "BCELL": nn.BCEWithLogitsLoss,
    }

    def __init__(
        self,
        hidden_size=50,
        act1_name="tanh",
        act2_name="softmax",
        obj_name="NLLL",
        max_epochs=1000,
        batch_size=32,
        optimizer="SGD",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        shuffle=True,
        transformer=None,
    ):
        super().__init__(
            hidden_size,
            act1_name,
            act2_name,
            obj_name,
            max_epochs,
            batch_size,
            optimizer,
            optimizer_paras,
            verbose,
            seed,
            shuffle,
            transformer,
        )

    def _training_targets(self, y):
        if self.act2_name not in ("softmax", "log_softmax", "logsoftmax", "sigmoid", "none", "identity"):
            raise ValueError("Classifier act2_name must be softmax, log_softmax, sigmoid or none")
        if self.obj_name in ("BCEL", "BCELL"):
            if not self.is_binary:
                raise ValueError("BCEL and BCELL require binary targets")
            return 1, "none", torch.tensor(y[:, None], dtype=torch.float32)
        return self.n_labels, "none", torch.tensor(y, dtype=torch.long)

    def _loss(self, criterion, logits, targets):
        if self.obj_name == "NLLL":
            return criterion(F.log_softmax(logits, dim=-1), targets)
        if self.obj_name == "BCEL":
            return criterion(torch.sigmoid(logits), targets)
        return criterion(logits, targets)

    def predict_proba(self, X):
        """Return one column per class in classes_ order."""
        logits = torch.from_numpy(self._raw_output(self._features(X)))
        if logits.shape[1] == 1:
            p = torch.sigmoid(logits).numpy()
            return np.hstack((1 - p, p))
        return torch.softmax(logits, dim=-1).numpy()
