import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import f1_score

from deforce import CfnClassifier, CfnRegressor, DfoCfnClassifier


@pytest.mark.parametrize("outputs", [1, 2])
def test_regression_objectives(outputs):
    rng = np.random.default_rng(42)
    X = rng.random((64, 3))
    y = rng.random((64, outputs))
    model = CfnRegressor(max_epochs=1, seed=2).fit(X, y)
    metrics = list(model.SUPPORTED_REG_METRICS)
    scores = model.evaluate(y, rng.random(y.shape), metrics)
    assert list(scores) == metrics
    assert all(np.size(value) == outputs and np.isfinite(value).all() for value in scores.values())


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (CfnClassifier, {"max_epochs": 2}),
        (DfoCfnClassifier, {"optimizer_paras": {"epoch": 1, "pop_size": 5}}),
    ],
)
def test_normalized_multiclass_sigmoid(cls, kwargs):
    X = np.tile(np.eye(3), (4, 1))
    y = np.tile(["A", "B", "C"], 4)
    model = cls(seed=1, act2_name="sigmoid", verbose=False, **kwargs).fit(X, y)
    p = model.predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1)
    if cls is DfoCfnClassifier:
        model.network.act2_func = expit
        scores = model.network.predict(X)
        np.testing.assert_allclose(p, scores / scores.sum(axis=1, keepdims=True))
    else:
        metrics = model.scores(X, y, {"F1S": {"average": "weighted"}, "TKAS": {"k": 1}})
        assert metrics["F1S"] == pytest.approx(f1_score(y, model.predict(X), average="weighted"))
        assert metrics["TKAS"] == pytest.approx(model.score(X, y))
