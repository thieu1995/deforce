#!/usr/bin/env python
# Created by "Thieu" at 10:02, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from scipy.special import expit, ndtr


def none(x):
    return x


def relu(x):
    return np.maximum(0, x)


def leaky_relu(x, alpha=0.01):
    return np.maximum(alpha * x, x)


def celu(x, alpha=1.0):
    return np.maximum(0, x) + np.minimum(0, alpha * (np.expm1(np.minimum(x / alpha, 0))))


def prelu(x, alpha=0.25):
    return np.where(x < 0, alpha * x, x)


def gelu(x, alpha=None):
    if alpha is None:
        return x * ndtr(x)
    return x / 2 * (1 + np.tanh(np.sqrt(2.0 / np.pi) * (x + alpha * x**3)))


def elu(x, alpha=1):
    return np.where(x < 0, alpha * (np.expm1(np.minimum(x, 0))), x)


def selu(x, alpha=1.6732632423543772, scale=1.0507009873554805):
    return np.where(x < 0, scale * alpha * (np.expm1(np.minimum(x, 0))), scale * x)


def rrelu(x, lower=1.0 / 8, upper=1.0 / 3):
    """Use the expected slope during inference and derivative-free optimization."""
    alpha = (lower + upper) / 2
    return np.where(x < 0, alpha * x, x)


def tanh(x):
    return np.tanh(x)


def hard_tanh(x, lower=-1.0, upper=1.0):
    return np.clip(x, lower, upper)


def sigmoid(x):
    return expit(x)


def hard_sigmoid(x, lower=-3.0, upper=3.0):
    return (np.clip(x, lower, upper) - lower) / (upper - lower)


def log_sigmoid(x):
    return -np.logaddexp(0, -x)


def swish(x):
    # = silu (pytorch)
    return x * expit(x)


def hard_swish(x, lower=-3.0, upper=3.0):
    return x * hard_sigmoid(x, lower, upper)


def soft_plus(x, beta=1.0):
    return np.logaddexp(0, beta * x) / beta


def mish(x, beta=1.0):
    return x * np.tanh(np.logaddexp(0, beta * x) / beta)


def soft_sign(x):
    return x / (1 + np.abs(x))


def tanh_shrink(x):
    return x - np.tanh(x)


def soft_shrink(x, alpha=0.5):
    return np.where(x < -alpha, x + alpha, np.where(x > alpha, x - alpha, 0))


def hard_shrink(x, alpha=0.5):
    return np.where(np.abs(x) > alpha, x, 0)


def softmin(x):
    return softmax(-x)


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def log_softmax(x):
    log_exp_x = x - np.max(x, axis=-1, keepdims=True)
    log_exp_x = log_exp_x - np.log(np.sum(np.exp(log_exp_x), axis=-1, keepdims=True))
    return log_exp_x


silu = swish
