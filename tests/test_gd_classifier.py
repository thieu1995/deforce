import numpy as np
import pytest
import torch
from sklearn.base import clone, is_classifier
from sklearn.metrics import log_loss, roc_auc_score

from deforce import CfnClassifier
from deforce.model.base_cfn_torch import CfnTorch


@pytest.mark.parametrize("loss", ["NLLL", "CEL", "BCEL", "BCELL"])
def test_binary_classifier(loss):
    X = np.linspace(-2, 2, 48)[:, None]
    y = np.where(X[:, 0] > 0, "yes", "no")
    model = CfnClassifier(
        hidden_size=(6, 3),
        act1_name=("tanh", "relu"),
        act2_name="sigmoid",
        obj_name=loss,
        max_epochs=12,
        optimizer="Adam",
        optimizer_paras={"lr": 0.05},
        seed=42,
    )
    assert is_classifier(clone(model))
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (48, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(model.predict(X[:1], return_prob=True), proba[:1], atol=1e-6)
    np.testing.assert_array_equal(model.predict(X), model.classes_[proba.argmax(axis=1)])
    scores = model.scores(X, y, ["AS", "CEL", "ROC-AUC", "F1S", "BAS", "APS", "ECE", "MCE"])
    assert scores["AS"] > 0.9
    assert scores["CEL"] == pytest.approx(log_loss(y, proba), abs=1e-6)
    assert scores["ROC-AUC"] == pytest.approx(roc_auc_score(y, proba[:, 1]))
    assert all(np.isfinite(list(scores.values())))


def test_softmax_over_outputs():
    net = CfnTorch(3, (5, 2), 3, act2_name="softmax")
    assert [layer.in_features for layer in net.hidden_layers] == [3, 8]
    assert net.output.in_features == 10
    x = torch.eye(3)
    torch.testing.assert_close(net(x).sum(dim=1), torch.ones(3))
    torch.testing.assert_close(net(x[:1]), net(x)[:1])


def test_multiclass_metrics_and_labels():
    X = np.tile(np.eye(3), (10, 1))
    y = np.tile([5, 7, 9], 10)
    model = CfnClassifier(hidden_size=6, max_epochs=5, seed=3).fit(X, y)
    scores = model.scores(X, y[:, None], list(model.SUPPORTED_CLS_METRICS))
    assert all(np.isfinite(list(scores.values())))
    assert model.predict(X[:1]).shape == (1,)
    assert model.score(X, y) == np.mean(model.predict(X) == y)
    with pytest.raises(ValueError, match="binary"):
        CfnClassifier(obj_name="BCEL").fit(X, y)
    with pytest.raises(ValueError, match="metric"):
        model.score(X, y, "MSE")


def test_failed_refit_does_not_relabel_old_weights():
    from sklearn.exceptions import NotFittedError

    model = CfnClassifier(max_epochs=1, seed=3).fit(np.eye(3), ["a", "b", "c"])
    model.set_params(obj_name="BCEL")
    with pytest.raises(ValueError, match="binary"):
        model.fit(np.eye(3), [1, 2, 3])
    with pytest.raises(NotFittedError):
        model.predict(np.eye(3))
