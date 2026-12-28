import numpy as np
import pytest

from deforce.toolkit import validators


def test_scalar_bounds():
    assert validators.check_int("width", np.int64(1), [1, 3]) == 1
    assert validators.check_float("lr", np.float32(0.5), (0, 1)) == 0.5
    assert validators.check_str("name", "tanh", ["tanh"]) == "tanh"
    assert validators.check_bool("shuffle", False) is False
    with pytest.raises(ValueError):
        validators.is_in_bound(1, [1])


@pytest.mark.parametrize(
    "check, value, bound",
    [
        (validators.check_int, 1.5, None),
        (validators.check_int, True, None),
        (validators.check_int, 1, (1, 2)),
        (validators.check_float, 0, (0, 1)),
        (validators.check_float, "0", None),
        (validators.check_str, "bad", ["valid"]),
        (validators.check_bool, 1, [True, False]),
    ],
)
def test_bad_scalar(check, value, bound):
    with pytest.raises(ValueError, match="parameter"):
        check("parameter", value, bound)


@pytest.mark.parametrize("check", [validators.check_tuple_float, validators.check_tuple_int])
def test_per_value_bounds(check):
    assert check("x", (1, 2), [[0, 1], (0, 3)]) == (1, 2)
    with pytest.raises(ValueError, match="one bound"):
        check("x", (1, 2), [[0, 1]])
    with pytest.raises(ValueError):
        check("x", (1,))
    with pytest.raises(ValueError):
        check("x", (1, 4), [[0, 1], (0, 3)])
