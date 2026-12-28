import numpy as np
import pytest
import torch
from sklearn.base import clone, is_regressor

from deforce import DfoCfnRegressor
from deforce.model.base_cfn_numpy import CfnNumpy
from deforce.model.base_cfn_torch import CfnTorch


def test_same_cascade_as_torch():
    args = (2, [3, 2], 1, ["tanh", "relu"], "none")
    net = CfnNumpy(*args)
    assert net.get_weights_size() == 3 * 3 + 6 * 2 + 8
    solution = np.linspace(-1, 1, net.get_weights_size())
    X = np.eye(2)
    original = net.predict(X)
    candidate = net.forward(X, solution)
    np.testing.assert_array_equal(net.predict(X), original)
    net.update_weights_from_solution(solution)
    torch_net = CfnTorch(*args).double()
    with torch.no_grad():
        for param, array in zip(torch_net.parameters(), net.get_weights().values()):
            param.copy_(torch.from_numpy(array.T.reshape(tuple(param.shape))))
        np.testing.assert_allclose(candidate, torch_net(torch.from_numpy(X)).numpy())
    with pytest.raises(ValueError, match="length"):
        net.update_weights_from_solution(solution[1:])


def test_multi_output_and_bounds():
    X = np.random.default_rng(42).uniform(size=(24, 2))
    y = X * 2 + 1
    model = DfoCfnRegressor(
        hidden_size=(5, 2), seed=12, verbose=False, optimizer_paras={"epoch": 2, "pop_size": 6}
    )
    assert is_regressor(clone(model))
    weights = np.array([0.3, 0.7])
    model.fit(X, y, lb=np.array([-2.0]), ub=2.0, obj_weights=weights)
    assert model.predict(X).shape == y.shape
    assert model.loss_train[-1] == pytest.approx(np.dot(model.score(X, y, "MSE"), weights))
    assert model.optimizer_.problem.lb.size == model.network.get_weights_size()
    with pytest.raises(ValueError, match="obj_weights"):
        model.fit(X, y, obj_weights=[0.1])
    with pytest.raises(ValueError, match="bound"):
        model.fit(X, y, lb=[0.0, 1.0])


def test_independent_parallel_candidates():
    X = np.linspace(0, 1, 20)[:, None]
    model = DfoCfnRegressor(seed=4, optimizer_paras={"epoch": 3, "pop_size": 8}, verbose=False, mode="swarm")
    model.fit(X, X.ravel())
    parallel = clone(model).set_params(mode="thread", n_workers=2).fit(X, X)
    np.testing.assert_array_equal(model.loss_train, parallel.loss_train)
    np.testing.assert_array_equal(model.predict(X), parallel.predict(X))
