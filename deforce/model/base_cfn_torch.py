"""Native PyTorch cascade networks and CPU training."""

import math

import numpy as np
import torch
from sklearn.base import clone
from torch import nn

from deforce.model._base import EstimatorMethods, check_seed, layout, positive_int


class _Linear(nn.Linear):
    """Use a fit-local generator, including for the initial weights."""

    def __init__(self, inputs, outputs, generator):
        self._generator = generator
        super().__init__(inputs, outputs)
        self._generator = None

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound, generator=self._generator)
        nn.init.uniform_(self.bias, -bound, bound, generator=self._generator)


class _RandomReLU(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, x):
        lower, upper = 1 / 8, 1 / 3
        slope = (lower + upper) / 2
        if self.training:
            slope = torch.empty_like(x).uniform_(lower, upper, generator=self.generator)
        return torch.where(x >= 0, x, slope * x)


_ACTIVATIONS = {
    "none": nn.Identity,
    "identity": nn.Identity,
    "relu": nn.ReLU,
    "relu6": nn.ReLU6,
    "leakyrelu": nn.LeakyReLU,
    "prelu": nn.PReLU,
    "celu": nn.CELU,
    "gelu": nn.GELU,
    "elu": nn.ELU,
    "selu": nn.SELU,
    "tanh": nn.Tanh,
    "hardtanh": nn.Hardtanh,
    "sigmoid": nn.Sigmoid,
    "hardsigmoid": nn.Hardsigmoid,
    "logsigmoid": nn.LogSigmoid,
    "silu": nn.SiLU,
    "swish": nn.SiLU,
    "hardswish": nn.Hardswish,
    "softplus": nn.Softplus,
    "mish": nn.Mish,
    "softsign": nn.Softsign,
    "tanhshrink": nn.Tanhshrink,
    "softshrink": nn.Softshrink,
    "hardshrink": nn.Hardshrink,
    "softmin": lambda: nn.Softmin(dim=-1),
    "softmax": lambda: nn.Softmax(dim=-1),
    "logsoftmax": lambda: nn.LogSoftmax(dim=-1),
    "threshold": lambda: nn.Threshold(0, 0),
}


def _activation(name, generator):
    key = str(name).lower().replace("_", "")
    if key == "rrelu":
        return _RandomReLU(generator)
    if key not in _ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}")
    return _ACTIVATIONS[key]()


class CfnTorch(nn.Module):
    """Each layer reads the input and every preceding hidden output."""

    SUPPORTED_ACTIVATIONS = [*_ACTIVATIONS, "rrelu"]

    def __init__(
        self, input_size, hidden_size, output_size, act1_name="tanh", act2_name="sigmoid", generator=None
    ):
        super().__init__()
        widths, names = layout(hidden_size, act1_name)
        self.hidden_layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        for width, name in zip(widths, names):
            self.hidden_layers.append(_Linear(input_size, width, generator))
            self.activations.append(_activation(name, generator))
            input_size += width
        self.output = _Linear(input_size, output_size, generator)
        self.act2_func = _activation(act2_name, generator)

    @property
    def hidden(self):
        return self.hidden_layers[0]

    def forward(self, x):
        for layer, activation in zip(self.hidden_layers, self.activations):
            x = torch.cat((x, activation(layer(x))), dim=-1)
        return self.act2_func(self.output(x))


class BaseCfnTorch(EstimatorMethods):
    SUPPORTED_OPTIMIZERS = (
        "Adadelta",
        "Adagrad",
        "Adam",
        "Adamax",
        "AdamW",
        "ASGD",
        "LBFGS",
        "NAdam",
        "RAdam",
        "RMSprop",
        "Rprop",
        "SGD",
    )

    def __init__(
        self,
        hidden_size=50,
        act1_name="tanh",
        act2_name="none",
        obj_name="MSE",
        max_epochs=1000,
        batch_size=32,
        optimizer="SGD",
        optimizer_paras=None,
        verbose=False,
        seed=None,
        shuffle=True,
        transformer=None,
    ):
        self.hidden_size = hidden_size
        self.act1_name = act1_name
        self.act2_name = act2_name
        self.obj_name = obj_name
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.verbose = verbose
        self.seed = seed
        self.shuffle = shuffle
        self.transformer = transformer

    def fit(self, X, y):
        """Train from scratch, using only the supplied samples."""
        seed = check_seed(self.seed)
        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        epochs = positive_int("max_epochs", self.max_epochs)
        size = len(X) if self.batch_size in (None, -1) else positive_int("batch_size", self.batch_size)
        if self.optimizer not in self.SUPPORTED_OPTIMIZERS:
            raise ValueError(f"Unknown torch optimizer {self.optimizer!r}")
        if self.obj_name not in self.SUPPORTED_LOSSES:
            raise ValueError(f"Expected obj_name in {tuple(self.SUPPORTED_LOSSES)}")
        X, y = self._prepare_data(X, y)
        self.transformer_ = None if self.transformer is None else clone(self.transformer)
        if self.transformer_ is not None:
            if seed is not None:
                # Cover nested sklearn pipelines, preserving explicit random states.
                defaults = {
                    key: seed
                    for key, value in self.transformer_.get_params(deep=True).items()
                    if key.split("__")[-1] == "random_state" and value is None
                }
                if defaults:
                    self.transformer_.set_params(**defaults)
            X = self.transformer_.fit_transform(X.copy(), y.copy())
        outputs, activation, targets = self._training_targets(y)
        features = torch.tensor(np.ascontiguousarray(X), dtype=torch.float32)
        net = CfnTorch(X.shape[1], self.hidden_size, outputs, self.act1_name, activation, generator).float()
        options = {
            k[len("optimizer__") :] if k.startswith("optimizer__") else k: v
            for k, v in (self.optimizer_paras or {}).items()
        }
        if self.optimizer == "SGD":
            options.setdefault("lr", 0.01)
        optimizer = getattr(torch.optim, self.optimizer)(net.parameters(), **options)
        criterion = self.SUPPORTED_LOSSES[self.obj_name]()
        history = []
        for epoch in range(epochs):
            indices = torch.randperm(len(X), generator=generator) if self.shuffle else torch.arange(len(X))
            total = 0.0
            for batch in indices.split(size):
                xb, yb = features[batch], targets[batch]

                # LBFGS can reevaluate a batch repeatedly during line search.
                # Each closure must use the same randomized activation slopes.
                state = generator.get_state() if self.optimizer == "LBFGS" else None

                def closure(xb=xb, yb=yb, state=state):
                    if state is not None:
                        generator.set_state(state)
                    optimizer.zero_grad()
                    loss = self._loss(criterion, net(xb), yb)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite training loss. Check input scaling and learning rate.")
                    loss.backward()
                    return loss.detach()

                total += optimizer.step(closure).item() * len(batch)
            history.append(total / len(X))
            if self.verbose:
                print(f"Epoch {epoch + 1}/{epochs} loss={history[-1]:.6g}")
        self.network_ = net.eval()
        self.loss_train = np.asarray(history)
        return self

    def _raw_output(self, X):
        if self.transformer_ is not None:
            X = self.transformer_.transform(X.copy())
        with torch.no_grad():
            return self.network_(torch.tensor(np.ascontiguousarray(X), dtype=torch.float32)).numpy()
