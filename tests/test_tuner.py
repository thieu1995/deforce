import os

import numpy as np
import pytest
from mealpy import IntegerVar, SequenceVar
from sklearn.base import clone
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from deforce import CfnClassifier, DfoTuneCfn


def tuner(**kwargs):
    config = dict(
        problem_type="classification",
        scoring="CEL",
        cv=3,
        bounds=[SequenceVar(valid_sets=[(3,), (5, 2)], name="hidden_size")],
        model_params={"max_epochs": 2, "transformer": StandardScaler()},
        optimizer_paras={"epoch": 1, "pop_size": 5},
        verbose=False,
        seed=42,
    )
    return DfoTuneCfn(**{**config, **kwargs})


def data():
    return np.arange(60).reshape(30, 2), np.repeat(["a", "b", "c"], 10)


def test_stratified_seeds_and_scoring(tmp_path):
    X, y = data()
    model = tuner().fit(X, y)
    assert len(set(model.fold_seeds_)) == 3
    assert model.best_estimator.seed == model.seed
    assert model.best_estimator.transformer_.n_samples_seen_ == len(X)
    assert not hasattr(model.model_params["transformer"], "mean_")
    scores = []
    for (train, valid), seed in zip(model.cv_splits_, model.fold_seeds_):
        assert not set(train).intersection(valid)
        assert len(np.unique(y[valid])) == 3
        candidate = CfnClassifier(**model.best_params, **model.model_params, seed=seed).fit(
            X[train], y[train]
        )
        scores.append(log_loss(y[valid], candidate.predict_proba(X[valid])))
    assert model.best_score_ == pytest.approx(np.mean(scores), abs=1e-6)
    assert model.minmax == "min"
    model.save_model(tmp_path)
    np.testing.assert_array_equal(model.load_model(tmp_path).predict(X), model.predict(X))
    repeat = clone(model).fit(X, y)
    assert repeat.best_params == model.best_params
    np.testing.assert_array_equal(repeat.loss_train, model.loss_train)
    np.testing.assert_array_equal(repeat.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize(
    "mode",
    [
        "thread",
        pytest.param(
            "process",
            marks=pytest.mark.skipif(
                (os.cpu_count() or 1) < 3, reason="MEALPY requires at least three CPUs for two processes"
            ),
        ),
    ],
)
def test_parallel_matches_swarm(mode):
    X, y = data()
    base = tuner(
        mode="swarm",
        cv=2,
        scoring="CEL",
        seed=0,
        model_params={"act1_name": "rrelu", "max_epochs": 2, "transformer": StandardScaler()},
    ).fit(X, y)
    parallel = clone(base).set_params(mode=mode, n_workers=2).fit(X, y)
    assert parallel.optimizer_.mode == mode
    assert base.best_params == parallel.best_params
    np.testing.assert_array_equal(base.loss_train, parallel.loss_train)
    np.testing.assert_array_equal(base.predict_proba(X), parallel.predict_proba(X))


def test_external_validation_never_used_for_refit():
    X, y = data()
    model = tuner(scoring=None).fit(X, y, validation_data=(X + 500, y))
    np.testing.assert_allclose(model.best_estimator.transformer_.mean_, X.mean(axis=0))
    assert model.scoring_ == "AS"
    assert len(model.cv_splits_) == 1
    assert model.cv_splits_[0][1].min() == len(X)


def test_grouped_regression():
    X, _ = data()
    groups = np.repeat(np.arange(6), 5)
    model = tuner(
        problem_type="regression",
        cv=GroupKFold(3),
        scoring="MAE",
        bounds=[IntegerVar(lb=(2, 2), ub=(4, 4), name="hidden_size")],
    )
    model.fit(X, X / 60, groups=groups)
    for train, valid in model.cv_splits_:
        assert not set(groups[train]).intersection(groups[valid])
    assert np.isfinite(model.best_score_)
    assert model.predict(X).shape == X.shape
    assert len(model.best_estimator.network.hidden_layers) == 2


@pytest.mark.parametrize(
    "options",
    [
        {"problem_type": "binary"},
        {"scoring": "MSE"},
        {"cv": 11},
        {"bounds": [IntegerVar(name="seed")]},
        {"mode": "bad"},
        {"n_workers": 2},
    ],
)
def test_reject_invalid_settings(options):
    with pytest.raises(ValueError):
        tuner(**options).fit(*data())


def test_single_class_validation_for_cross_entropy():
    X, y = data()
    model = tuner(scoring="CEL").fit(X, y, validation_data=(X[:4] + 1, y[:4]))
    assert np.isfinite(model.best_score_)


def test_custom_splitter_seed_and_isolation():
    from sklearn.model_selection import RepeatedKFold, ShuffleSplit

    from deforce.model.dfo_tune_cfn import _folds

    X, y = data()
    for cv in (ShuffleSplit(n_splits=2), RepeatedKFold(n_splits=2, n_repeats=2)):
        a = _folds(cv, X, y, False, 0, None)
        b = _folds(cv, X, y, False, 0, None)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left[0], right[0])
            np.testing.assert_array_equal(left[1], right[1])
        assert cv.random_state is None
        assert not np.array_equal(a[0][1], _folds(cv, X, y, False, 42, None)[0][1])


def test_custom_cv_rejects_leakage_and_handles_masks():
    from deforce.model.dfo_tune_cfn import _folds

    class Split:
        def __init__(self, train, valid):
            self.train = train
            self.valid = valid

        def split(self, X, y, groups):
            yield self.train, self.valid

    X, y = data()
    with pytest.raises(ValueError, match="range"):
        _folds(Split([0, -1], [29]), X, y, False, 42, None)
    with pytest.raises(ValueError, match="disjoint"):
        _folds(Split([0, 1], [1]), X, y, False, 42, None)
    mask = np.arange(len(X)) % 2 == 0
    folds = _folds(Split(mask, ~mask), X, y, True, 42, None)
    np.testing.assert_array_equal(folds[0][0], np.flatnonzero(mask))
