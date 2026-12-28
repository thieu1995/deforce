#!/usr/bin/env python
# Created by "Thieu" at 12:36, 17/09/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import numpy as np
from scipy.special import boxcox, boxcox1p, inv_boxcox, inv_boxcox1p
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted


class ObjectiveScaler:
    """
    For label scaler in classification (binary and multiple classification)
    """

    def __init__(self, obj_name="sigmoid", ohe_scaler=None):
        """
        ohe_scaler: Need to be an instance of One-Hot-Encoder for softmax scaler (multiple classification problem)
        """
        self.obj_name = obj_name
        self.ohe_scaler = ohe_scaler

    def transform(self, data):
        if self.obj_name == "sigmoid" or self.obj_name == "self":
            return data
        elif self.obj_name == "hinge":
            data = np.squeeze(np.array(data))
            data[np.where(data == 0)] = -1
            return data
        elif self.obj_name == "softmax":
            data = self.ohe_scaler.transform(np.reshape(data, (-1, 1)))
            return data

    def inverse_transform(self, data):
        if self.obj_name == "sigmoid":
            data = np.squeeze(np.array(data))
            data = np.rint(data).astype(int)
        elif self.obj_name == "hinge":
            data = np.squeeze(np.array(data))
            data = np.ceil(data).astype(int)
            data[np.where(data == -1)] = 0
        elif self.obj_name == "softmax":
            data = self.ohe_scaler.inverse_transform(np.atleast_2d(data)).ravel()
        return data


class Log1pScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm to each element of the input data
        return np.log1p(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.expm1(X)


class LogeScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm (base e) to each element of the input data
        return np.log(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.exp(X)


class SqrtScaler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # SqrtScaler doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the square root transformation to each element of the input data
        return np.sqrt(X)

    def inverse_transform(self, X):
        # Apply the square of each element to reverse the square root transformation
        return X**2


class _PowerScaler(TransformerMixin, BaseEstimator):
    def __init__(self, lmbda=None):
        self.lmbda = lmbda

    def fit(self, X, y=None):
        # Estimate each column independently and recompute on every fit.
        if self.lmbda is None:
            transformer = PowerTransformer(method=self.method, standardize=False).fit(X)
            self.lambdas_ = transformer.lambdas_
        else:
            self.lambdas_ = np.asarray(self.lmbda, dtype=float)
        return self


class BoxCoxScaler(_PowerScaler):
    method = "box-cox"

    def transform(self, X):
        if np.any(np.asarray(X) <= 0):
            raise ValueError("Box-Cox requires strictly positive inputs")
        return boxcox(X, self.lambdas_)

    def inverse_transform(self, X):
        return inv_boxcox(X, self.lambdas_)


class YeoJohnsonScaler(_PowerScaler):
    method = "yeo-johnson"

    def _apply(self, X, function):
        X = np.asarray(X)
        powers = np.where(X >= 0, self.lambdas_, 2 - self.lambdas_)
        return np.sign(X) * function(np.abs(X), powers)

    def transform(self, X):
        return self._apply(X, boxcox1p)

    def inverse_transform(self, X):
        return self._apply(X, inv_boxcox1p)


class SinhArcSinhScaler(TransformerMixin, BaseEstimator):
    # https://stats.stackexchange.com/questions/43482/transformation-to-increase-kurtosis-and-skewness-of-normal-r-v
    def __init__(self, epsilon=0.1, delta=1.0):
        self.epsilon = epsilon
        self.delta = delta

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.sinh(self.delta * np.arcsinh(X) - self.epsilon)

    def inverse_transform(self, X):
        return np.sinh((np.arcsinh(X) + self.epsilon) / self.delta)


class DataTransformer(TransformerMixin, BaseEstimator):
    SUPPORTED_SCALERS = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "max-abs": MaxAbsScaler,
        "log1p": Log1pScaler,
        "loge": LogeScaler,
        "sqrt": SqrtScaler,
        "sinh-arc-sinh": SinhArcSinhScaler,
        "robust": RobustScaler,
        "box-cox": BoxCoxScaler,
        "yeo-johnson": YeoJohnsonScaler,
    }

    def __init__(self, scaling_methods=("standard",), list_dict_paras=None):
        self.scaling_methods = scaling_methods
        self.list_dict_paras = list_dict_paras

    def fit(self, X, y=None):
        """Fit each step to the output of the previous step, using training data only."""
        methods = self.scaling_methods
        if isinstance(methods, str):
            methods = (methods,)
        if not isinstance(methods, (tuple, list, np.ndarray)) or len(methods) == 0:
            raise ValueError("Provide at least one scaling method")
        options = self.list_dict_paras
        if options is None:
            options = [None] * len(methods)
        elif isinstance(options, dict):
            options = [options]
        if len(options) != len(methods):
            raise ValueError("Provide one parameter dictionary or None per scaling method")
        # TransformerMixin.fit_transform calls transform on the original input.
        # Fit on a private copy so in-place steps cannot scale that input twice.
        X = np.array(X, copy=True)
        scalers = []
        for method, params in zip(methods, options):
            if method not in self.SUPPORTED_SCALERS:
                raise ValueError(f"Unknown scaling method {method!r}")
            if params is not None and not isinstance(params, dict):
                raise TypeError("Scaler parameters must be dictionaries or None")
            scaler = self.SUPPORTED_SCALERS[method](**(params or {}))
            X = scaler.fit_transform(X)
            scalers.append(scaler)
        self.scalers_ = scalers
        return self

    @property
    def scalers(self):
        check_is_fitted(self, "scalers_")
        return self.scalers_

    def transform(self, X):
        for scaler in self.scalers:
            X = scaler.transform(X)
        return X

    def inverse_transform(self, X):
        for scaler in reversed(self.scalers):
            X = scaler.inverse_transform(X)
        return X
