import numpy as np
import pytest
from scipy.stats import yeojohnson
from sklearn.base import clone
from sklearn.preprocessing import PowerTransformer

from deforce import Data, DataTransformer
from deforce.toolkit.preprocessor import LabelEncoder, TimeSeriesDifferencer


@pytest.mark.parametrize("power", [0.0, 1.2, 2.0, None])
def test_yeo_johnson_and_inverse(power):
    X = np.array([[-3, 5], [0, -6], [1, 0], [8, 2]], dtype=float)
    scaler = DataTransformer("yeo-johnson", {"lmbda": power})
    scaled = clone(scaler).fit_transform(X)
    if power is None:
        expected = PowerTransformer(standardize=False).fit_transform(X)
    else:
        expected = yeojohnson(X.ravel(), lmbda=power).reshape(X.shape)
    np.testing.assert_allclose(scaled, expected, atol=1e-10)
    np.testing.assert_allclose(scaler.fit(X).inverse_transform(scaled), X, atol=1e-10)


@pytest.mark.parametrize("name", DataTransformer.SUPPORTED_SCALERS)
def test_scaling_round_trip(name):
    X = np.arange(1, 13).reshape(6, 2).astype(float)
    scaled, transformer = Data.scale(X, (name, "minmax"))
    np.testing.assert_allclose(transformer.inverse_transform(scaled), X)
    assert transformer.transform(X[:1]).shape == (1, 2)


def test_scaler_parameter_mismatch():
    with pytest.raises(ValueError, match="one parameter"):
        DataTransformer(("standard", "minmax"), [{}]).fit(np.eye(3))


def test_split_and_encoder():
    data = Data(np.eye(10), ["A", "B"] * 5)
    X_train, X_test, y_train, y_test = data.split_train_test(stratify=data.y, inplace=False)
    assert data.X_train is None
    assert len(X_train) == 8 and len(X_test) == 2
    encoder = LabelEncoder().fit(y_train)
    np.testing.assert_array_equal(encoder.inverse_transform(encoder.transform(y_test[:1])), y_test[:1, 0])
    with pytest.raises(ValueError, match="Unknown label"):
        encoder.transform(["C"])


def test_differencing():
    differencer = TimeSeriesDifferencer(2)
    with pytest.raises(ValueError, match="Original data"):
        differencer.inverse_difference([1])
    series = [2, 5, 6, 9]
    np.testing.assert_array_equal(differencer.inverse_difference(differencer.difference(series)), series[2:])


def test_inplace_steps_only_transform_once():
    X = np.arange(20, dtype=float).reshape(-1, 2)
    expected = DataTransformer(("standard", "minmax")).fit_transform(X)
    actual = DataTransformer(("standard", "minmax"), [{"copy": False}, {"copy": False}]).fit_transform(X)
    np.testing.assert_allclose(actual, expected)
