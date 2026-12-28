"""NumPy cascade forward propagation and MEALPY weight optimization."""

import numpy as np
from mealpy import FloatVar, Problem

from deforce.model._base import EstimatorMethods, check_seed, layout
from deforce.model._mealpy import OPTIMIZERS, make_optimizer, solve
from deforce.toolkit import activators
from deforce.toolkit.metrics import classification_metrics, regression_metrics

_ACTIVATIONS = (
    "none",
    "relu",
    "leaky_relu",
    "celu",
    "prelu",
    "gelu",
    "elu",
    "selu",
    "rrelu",
    "tanh",
    "hard_tanh",
    "sigmoid",
    "hard_sigmoid",
    "log_sigmoid",
    "swish",
    "hard_swish",
    "soft_plus",
    "mish",
    "soft_sign",
    "tanh_shrink",
    "soft_shrink",
    "hard_shrink",
    "softmin",
    "softmax",
    "log_softmax",
    "silu",
)


def _activation(name):
    key = str(name).lower().replace("_", "")
    if key == "identity":
        return activators.none
    for candidate in _ACTIVATIONS:
        if candidate.replace("_", "") == key:
            return getattr(activators, candidate)
    raise ValueError(f"Unknown activation {name!r}")


class CfnNumpy:
    """A cascade with an ordered weight matrix and bias for each layer."""

    def __init__(self, input_size=5, hidden_size=10, output_size=1, act1_name="tanh", act2_name="sigmoid"):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        widths, names = layout(hidden_size, act1_name)
        self.activations = tuple(_activation(name) for name in names)
        self.act2_func = _activation(act2_name)
        self.weights = {}
        for i, width in enumerate(widths):
            self.weights["weights_ih" if i == 0 else f"weights_h{i}"] = np.ones((input_size, width))
            self.weights["biases_h" if i == 0 else f"biases_h{i}"] = np.zeros((1, width))
            input_size += width
        self.weights["weights_ioho"] = np.ones((input_size, output_size))
        self.weights["biases_o"] = np.zeros((1, output_size))

    def forward(self, inputs, solution=None):
        """Evaluate a candidate locally, without changing another worker's weights."""
        weights = self.weights if solution is None else self._unpack(solution)
        params = iter(weights.values())
        x = np.asarray(inputs)
        for activation in self.activations:
            hidden = activation(x @ next(params) + next(params))
            x = np.concatenate((x, hidden), axis=1)
        return self.act2_func(x @ next(params) + next(params))

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.forward(X)

    def get_weights(self):
        return self.weights

    def set_weights(self, weights):
        if self.weights.keys() != weights.keys() or any(
            old.shape != np.shape(weights[key]) for key, old in self.weights.items()
        ):
            raise ValueError("Weight names and shapes must match the network")
        self.weights = {key: np.asarray(weights[key]) for key in self.weights}

    def get_weights_size(self):
        return sum(layer.size for layer in self.weights.values())

    def _unpack(self, solution):
        solution = np.asarray(solution)
        if solution.shape != (self.get_weights_size(),):
            raise ValueError("Solution length does not match the number of network parameters")
        result = {}
        start = 0
        for key, layer in self.weights.items():
            stop = start + layer.size
            result[key] = solution[start:stop].reshape(layer.shape)
            start = stop
        return result

    def update_weights_from_solution(self, solution):
        self.weights = self._unpack(np.array(solution, copy=True))


class _WeightProblem(Problem):
    def obj_func(self, solution):
        output = self.network.forward(self.X, solution)
        if self.classification:
            return classification_metrics(self.y, output, [self.metric])[self.metric]
        return regression_metrics(self.y, output, [self.metric], self.X.shape[1])[self.metric]


def _bounds(lb, ub, size):
    def expand(values):
        array = np.atleast_1d(np.asarray(values, dtype=float))
        if array.shape not in ((1,), (size,)) or not np.isfinite(array).all():
            raise ValueError(f"Each bound must have length 1 or {size} and contain finite values")
        return np.broadcast_to(array, (size,)).copy()

    low, high = expand(lb), expand(ub)
    if np.any(low >= high):
        raise ValueError("Each lower bound must be less than its upper bound")
    return FloatVar(lb=low, ub=high)


class BaseDfoCfn(EstimatorMethods):
    SUPPORTED_OPTIMIZERS = tuple(OPTIMIZERS)
    SUPPORTED_ACTIVATIONS = _ACTIVATIONS
    SUPPORTED_CLS_OBJECTIVES = EstimatorMethods.SUPPORTED_CLS_METRICS
    SUPPORTED_REG_OBJECTIVES = EstimatorMethods.SUPPORTED_REG_METRICS

    def __init__(
        self,
        hidden_size=50,
        act1_name="tanh",
        act2_name="none",
        obj_name="MSE",
        optimizer="OriginalWOA",
        optimizer_paras=None,
        verbose=True,
        seed=None,
        mode="single",
        n_workers=None,
    ):
        self.hidden_size = hidden_size
        self.act1_name = act1_name
        self.act2_name = act2_name
        self.obj_name = obj_name
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.verbose = verbose
        self.seed = seed
        self.mode = mode
        self.n_workers = n_workers

    def fit(self, X, y, lb=(-1.0,), ub=(1.0,), save_population=False, obj_weights=None):
        """Optimize weights within scalar or per-parameter bounds, starting from a fresh population."""
        seed = check_seed(self.seed)
        X, y = self._prepare_data(X, y)
        if self._classification:
            objectives = self.SUPPORTED_CLS_OBJECTIVES
            if self.act2_name not in ("softmax", "log_softmax", "logsoftmax", "sigmoid", "none", "identity"):
                raise ValueError("Classifier act2_name must be softmax, log_softmax, sigmoid or none")
            outputs, activation = self.n_labels, "softmax"
            if obj_weights is not None:
                raise ValueError("obj_weights is only supported for regression")
        else:
            objectives = self.SUPPORTED_REG_OBJECTIVES
            outputs, activation = (1 if y.ndim == 1 else y.shape[1]), self.act2_name
            if obj_weights is None:
                obj_weights = np.full(outputs, 1.0 / outputs)
            else:
                obj_weights = np.asarray(obj_weights, dtype=float)
                if (
                    obj_weights.shape != (outputs,)
                    or not np.isfinite(obj_weights).all()
                    or np.any(obj_weights < 0)
                    or not np.any(obj_weights > 0)
                ):
                    raise ValueError(
                        "obj_weights must contain a nonnegative weight per output with positive sum"
                    )
        if self.obj_name not in objectives:
            raise ValueError(f"Unsupported objective {self.obj_name!r} for {type(self).__name__}")
        network = CfnNumpy(X.shape[1], self.hidden_size, outputs, self.act1_name, activation)
        problem = _WeightProblem(
            bounds=_bounds(lb, ub, network.get_weights_size()),
            minmax=objectives[self.obj_name],
            network=network,
            X=X,
            y=y,
            metric=self.obj_name,
            classification=self._classification,
            log_to="console" if self.verbose else None,
            save_population=save_population,
            obj_weights=obj_weights,
        )
        self.optimizer_ = make_optimizer(self.optimizer, self.optimizer_paras)
        best = solve(self.optimizer_, problem, seed, self.mode, self.n_workers)
        network.update_weights_from_solution(best.solution)
        self.network_ = network
        self.loss_train = np.asarray(self.optimizer_.history.list_global_best_fit)
        return self

    def _raw_output(self, X):
        return self.network_.predict(X)
