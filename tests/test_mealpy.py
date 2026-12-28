import pytest
from mealpy import WOA

from deforce.model._mealpy import make_optimizer


def test_optimizer_class_and_instance():
    original = make_optimizer("OriginalWOA", {"epoch": 2, "pop_size": 5})
    assert isinstance(original, WOA.OriginalWOA)
    copy = make_optimizer(original, {"epoch": 1})
    assert copy.epoch == 1
    assert original.epoch == 2
    with pytest.raises(ValueError, match="Unknown MEALPY"):
        make_optimizer("WOA", None)
