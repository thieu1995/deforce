import numpy as np
import pytest
import torch
from sklearn.base import clone, is_regressor
from sklearn.preprocessing import StandardScaler

from deforce import CfnRegressor


def test_regression_reproducibility(tmp_path):
    X = np.random.default_rng(42).normal(size=(40, 3))
    y = 2 * X[:, :2] + 1
    model = CfnRegressor(
        hidden_size=[6, 4],
        act1_name=["rrelu", "prelu"],
        max_epochs=15,
        batch_size=10,
        optimizer="Adam",
        optimizer_paras={"lr": 0.03},
        transformer=StandardScaler(),
        seed=0,
    )
    assert is_regressor(clone(model))
    state = torch.random.get_rng_state()
    model.fit(X, y)
    pred, history = model.predict(X), model.loss_train
    assert torch.equal(state, torch.random.get_rng_state())
    assert pred.shape == y.shape
    assert model.score(X, y) > 0.8
    assert history[-1] < history[0]
    np.testing.assert_allclose(model.score(X, y, "MSE"), np.mean((y - pred) ** 2, axis=0))
    model.fit(X, y)
    np.testing.assert_array_equal(model.predict(X), pred)
    np.testing.assert_array_equal(history, model.loss_train)
    assert not np.array_equal(clone(model).set_params(seed=1).fit(X, y).predict(X), pred)
    model.save_model(tmp_path)
    np.testing.assert_array_equal(model.load_model(tmp_path).predict(X), pred)
    model.save_y_predicted(X, y, tmp_path)
    assert (tmp_path / "y_predicted.csv").read_text().startswith("y_true_0,y_true_1,y_pred_0,y_pred_1")


def test_shallow_lbfgs():
    X = np.linspace(0, 1, 15)[:, None]
    model = CfnRegressor(
        hidden_size=3,
        act2_name="sigmoid",
        optimizer="LBFGS",
        seed=1,
        optimizer_paras={"max_iter": 3},
        max_epochs=2,
        batch_size=-1,
    ).fit(X, X.ravel())
    assert model.predict(X).shape == X.shape
    assert len(model.loss_train) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_size": []},
        {"hidden_size": [1, -2]},
        {"act1_name": ["tanh", "relu"]},
        {"act1_name": "unknown"},
        {"batch_size": 0},
        {"seed": -2},
        {"max_epochs": 1.5},
    ],
)
def test_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        CfnRegressor(**kwargs).fit([[1], [2]], [1, 2])


@pytest.mark.parametrize("optimizer", CfnRegressor.SUPPORTED_OPTIMIZERS)
def test_supported_optimizers(optimizer):
    X = np.eye(4)
    model = CfnRegressor(optimizer=optimizer, hidden_size=3, seed=10, max_epochs=1)
    model.fit(X, X[:, 0])
    assert np.isfinite(model.loss_train).all()
    assert np.isfinite(model.predict(X)).all()


def test_stochastic_transformer_is_local_and_repeatable():
    from sklearn.pipeline import make_pipeline
    from sklearn.random_projection import GaussianRandomProjection

    X = np.random.default_rng(42).normal(size=(50, 5))
    original = X.copy()
    transformer = make_pipeline(StandardScaler(copy=False), GaussianRandomProjection(n_components=3))
    model = CfnRegressor(transformer=transformer, max_epochs=2, seed=0)
    predictions = model.fit(X, X[:, 0]).predict(X)
    np.testing.assert_array_equal(X, original)
    np.testing.assert_array_equal(predictions, model.fit(X, X[:, 0]).predict(X))
    assert transformer.steps[-1][1].random_state is None
    assert model.transformer_.steps[-1][1].random_state == 0


def test_torch_default_dtype_and_reset():
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = CfnRegressor(seed=42, max_epochs=1).fit(np.eye(3), np.arange(3))
        assert np.isfinite(model.predict(np.eye(3))).all()
        model.network.output.reset_parameters()
    finally:
        torch.set_default_dtype(original)


def test_lbfgs_reevaluates_the_same_randomized_objective(monkeypatch):
    def reevaluate(self, closure):
        first = closure()
        torch.testing.assert_close(first, closure(), rtol=0, atol=0)
        return first

    monkeypatch.setattr(torch.optim.LBFGS, "step", reevaluate)
    X = np.linspace(-1, 1, 20)[:, None]
    CfnRegressor(optimizer="LBFGS", seed=7, act1_name="rrelu", max_epochs=1).fit(X, X)
