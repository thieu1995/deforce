"""Small validation helpers for scalar and sequence parameters."""

from numbers import Integral, Real


def is_in_bound(value, bound):
    """Use a list for a closed interval and a tuple for an open interval."""
    if not isinstance(bound, (tuple, list)) or len(bound) != 2:
        raise ValueError("A bound must contain exactly two endpoints")
    low, high = bound
    return low < value < high if isinstance(bound, tuple) else low <= value <= high


def is_str_in_list(value, my_list):
    return isinstance(value, str) and my_list is not None and value in my_list


def check_int(name, value, bound=None):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if bound is not None and not is_in_bound(value, bound):
        raise ValueError(f"{name} must be in {bound}")
    return int(value)


def check_float(name, value, bound=None):
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number")
    if bound is not None and not is_in_bound(value, bound):
        raise ValueError(f"{name} must be in {bound}")
    return float(value)


def check_str(name, value, bound=None):
    if not isinstance(value, str) or (bound is not None and not is_str_in_list(value, bound)):
        raise ValueError(f"Invalid string for {name}, expected one of {bound}")
    return value


def check_bool(name, value, bound=(True, False)):
    if not isinstance(value, bool) or value not in bound:
        raise ValueError(f"{name} must be a boolean in {bound}")
    return value


def _check_sequence(name, values, bounds, check):
    if not isinstance(values, (tuple, list)) or len(values) < 2:
        raise ValueError(f"{name} must contain at least two values")
    if bounds is not None and len(bounds) != len(values):
        raise ValueError(f"{name} requires one bound per value")
    for index, value in enumerate(values):
        check(f"{name}[{index}]", value, None if bounds is None else bounds[index])
    return values


def check_tuple_int(name, values, bounds=None):
    return _check_sequence(name, values, bounds, check_int)


def check_tuple_float(name, values, bounds=None):
    return _check_sequence(name, values, bounds, check_float)
