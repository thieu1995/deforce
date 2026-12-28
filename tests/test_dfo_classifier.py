import numpy as np
import pytest
from sklearn.base import clone, is_classifier

from deforce import DfoCfnClassifier
from deforce.toolkit import activators


@pytest.mark.parametrize("classes, objective", [(2, "CEL"), (3, "BAS"), (3, "ECE")])
def test_classifier(classes, objective):
    X = np.tile(np.eye(classes), (10, 1))
    y = np.tile(list("abc")[:classes], 10)
    model = DfoCfnClassifier(
        hidden_size=(3, 2),
        act1_name=("rrelu", "hard_shrink"),
        obj_name=objective,
        optimizer_paras={"epoch": 2, "pop_size": 6},
        verbose=False,
        seed=0,
    )
    assert is_classifier(clone(model))
    model.fit(X, y[:, None])
    pred = model.predict_proba(X)
    assert pred.shape == (len(y), classes)
    np.testing.assert_allclose(pred.sum(axis=1), 1)
    np.testing.assert_array_equal(model.predict(X[:1]), model.classes_[pred[:1].argmax(axis=1)])
    assert model.loss_train[-1] == pytest.approx(model.score(X, y, objective))
    np.testing.assert_array_equal(model.fit(X, y).predict_proba(X), pred)


def test_stable_activations():
    x = np.array([[-1000.0, 0.0, 1000.0]])
    with np.errstate(over="raise"):
        for name in DfoCfnClassifier.SUPPORTED_ACTIVATIONS:
            assert np.isfinite(getattr(activators, name)(x)).all()
    np.testing.assert_array_equal(activators.hard_shrink(x), x)
