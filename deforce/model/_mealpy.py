"""Common MEALPY integration for training and model selection."""

from copy import deepcopy

from mealpy import Optimizer, get_all_optimizers


OPTIMIZERS = get_all_optimizers(verbose=False)


def make_optimizer(optimizer, parameters, default_epochs=100):
    """Build an independent optimizer without modifying the caller's instance."""
    if parameters is not None and not isinstance(parameters, dict):
        raise TypeError("optimizer_paras must be a dictionary or None")
    if isinstance(optimizer, str):
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"Unknown MEALPY optimizer class {optimizer!r}")
        if parameters is None:
            parameters = {"epoch": default_epochs, "pop_size": 50}
        return OPTIMIZERS[optimizer](**parameters)
    if isinstance(optimizer, Optimizer):
        instance = deepcopy(optimizer)
        if parameters:
            instance.set_parameters(parameters)
        return instance
    raise TypeError("optimizer must be a MEALPY class name or Optimizer instance")
