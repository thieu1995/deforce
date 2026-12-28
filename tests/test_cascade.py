"""Cross-check cascade connectivity independently of either backend."""

import numpy as np
import pytest
import torch

from deforce import DfoCfnRegressor
from deforce.model.base_cfn_numpy import CfnNumpy
from deforce.model.base_cfn_torch import CfnTorch, _activation
from deforce.toolkit import activators


def test_three_layer_direct_paths_and_gradients():
    # Coefficients correspond to [input, h1, h2, h3] in that order.
    layers = [[2], [3, 5], [7, 11, 13], [17, 19, 23, 29]]
    biases = [1, -2, 3, -4]
    args = (1, (1, 1, 1), 1, "none", "none")
    net = CfnTorch(*args).double()
    flat = []
    with torch.no_grad():
        for layer, weights, bias in zip([*net.hidden_layers, net.output], layers, biases):
            flat.extend([*weights, bias])
            layer.weight.copy_(torch.tensor([weights]))
            layer.bias.fill_(bias)
    # h1 = 2x + 1, h2 = 13x + 3, h3 = 198x + 53.
    slope = 17 + 19 * 2 + 23 * 13 + 29 * 198
    offset = 19 + 23 * 3 + 29 * 53 - 4
    X = np.array([[-0.5], [0.0], [1.0]])
    expected = X * slope + offset
    np.testing.assert_array_equal(CfnNumpy(*args).forward(X, flat), expected)
    x = torch.from_numpy(X).requires_grad_()
    pred = net(x)
    np.testing.assert_array_equal(pred.detach().numpy(), expected)
    pred.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, slope))
    assert all(layer.weight.grad.abs().sum() > 0 for layer in net.hidden_layers)


@pytest.mark.parametrize("name", DfoCfnRegressor.SUPPORTED_ACTIVATIONS)
def test_common_activation_at_initialization(name):
    x = np.array([[-4.0, -2.7, -1.2, -0.5, 0.0, 0.5, 1.0, 2.7, 4.0]])
    fn = _activation(name, None).double().eval()
    expected = fn(torch.from_numpy(x)).detach().numpy()
    np.testing.assert_allclose(getattr(activators, name)(x), expected, atol=1e-10)
