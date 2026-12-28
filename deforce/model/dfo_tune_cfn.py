"""Reproducible MEALPY hyperparameter search for torch cascade networks."""

from copy import deepcopy
from numbers import Integral

import numpy as np
from mealpy import Problem
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from deforce.model._base import Persistence, check_seed, training_data
from deforce.model._mealpy import make_optimizer, solve
from deforce.model.gd_cfn import CfnClassifier, CfnRegressor
from deforce.toolkit.metrics import get_all_classification_metrics, get_all_regression_metrics


def _indices(values, size):
    """Normalize splitter masks and reject invalid indices before testing overlap."""
    indices = np.asarray(values)
    if indices.ndim != 1:
        raise ValueError("Fold indices must be one-dimensional")
    if indices.dtype.kind == "b":
        if len(indices) != size:
            raise ValueError("Fold mask must match the sample count")
        indices = np.flatnonzero(indices)
    if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= size):
        raise ValueError("Fold indices must be integers within the sample range")
    return indices.copy()


def _folds(cv, X, y, classification, seed, groups):
    if groups is not None:
        check_consistent_length(X, groups)
    if isinstance(cv, Integral):
        if groups is not None:
            raise ValueError("Pass a group-aware cv splitter when supplying groups")
        if classification and np.min(np.unique(y, return_counts=True)[1]) < cv:
            raise ValueError("Each class must have at least cv samples for stratified validation")
        splitter = StratifiedKFold if classification else KFold
        cv = splitter(n_splits=int(cv), shuffle=True, random_state=seed)
    elif hasattr(cv, "split"):
        cv = deepcopy(cv)
        # ShuffleSplit and RepeatedKFold have random_state but no shuffle flag.
        if (
            seed is not None
            and getattr(cv, "shuffle", True)
            and hasattr(cv, "random_state")
            and cv.random_state is None
        ):
            cv.random_state = seed
    else:
        raise ValueError("cv must be an integer or a cross-validation splitter")
    folds = tuple(
        (_indices(train, len(X)), _indices(valid, len(X))) for train, valid in cv.split(X, y, groups)
    )
    if not folds:
        raise ValueError("cv produced no validation folds")
    for train, valid in folds:
        if not len(train) or not len(valid) or np.intersect1d(train, valid).size:
            raise ValueError("Training and validation folds must be nonempty and disjoint")
        if groups is not None and np.intersect1d(np.asarray(groups)[train], np.asarray(groups)[valid]).size:
            raise ValueError("A group occurs in both training and validation")
        if classification and len(np.unique(y[train])) != len(np.unique(y)):
            raise ValueError("Every training fold must contain all classes")
    return folds


class HyperparameterProblem(Problem):
    """Evaluate every candidate on the same folds with fresh, fold-local models."""

    def obj_func(self, solution):
        params = {**self.model_params, **self.decode_solution(solution)}
        scores = []
        for (train, valid), seed in zip(self.folds, self.fold_seeds):
            model = self.model_class(**params, seed=seed)
            model.fit(self.X[train], self.y[train])
            scores.append(np.mean(model.score(self.X[valid], self.y[valid], method=self.metric)))
        result = float(np.mean(scores))
        if not np.isfinite(result):
            raise ValueError(f"{self.metric} returned a non-finite validation score")
        return result


class DfoTuneCfn(Persistence, BaseEstimator):
    """Tune a CfnRegressor or CfnClassifier on development data.

    Use MEALPY bounds named after estimator parameters. model_params supplies
    fixed options such as a transformer, which is cloned inside each fit.
    Integer cv uses shuffled KFold for regression or StratifiedKFold for
    classification. A scikit-learn splitter can be supplied instead.

    mode selects MEALPY's single, swarm, thread or process scheduling.
    Parallelism is across candidates. Each candidate evaluates folds in order.
    """

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()

    def __init__(
        self,
        problem_type="regression",
        bounds=None,
        cv=5,
        scoring=None,
        optimizer="OriginalWOA",
        optimizer_paras=None,
        verbose=True,
        seed=None,
        mode="single",
        n_workers=None,
        model_params=None,
    ):
        self.problem_type = problem_type
        self.bounds = bounds
        self.cv = cv
        self.scoring = scoring
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.verbose = verbose
        self.seed = seed
        self.mode = mode
        self.n_workers = n_workers
        self.model_params = model_params

    def fit(self, X, y, *, groups=None, validation_data=None):
        """Search on CV folds or a supplied validation pair, then refit on X, y only.

        Keep the final test set outside this call. Providing validation_data
        replaces cv and cannot be combined with groups.
        """
        seed = check_seed(self.seed)
        if self.problem_type not in ("regression", "classification"):
            raise ValueError("problem_type must be regression or classification")
        classification = self.problem_type == "classification"
        model_class = CfnClassifier if classification else CfnRegressor
        metrics = self.SUPPORTED_CLS_METRICS if classification else self.SUPPORTED_REG_METRICS
        metric = self.scoring if self.scoring is not None else ("AS" if classification else "MSE")
        if metric not in metrics:
            raise ValueError(f"Unknown scoring objective {metric!r} for {self.problem_type}")
        params = dict(self.model_params or {})
        bounds = self.bounds if isinstance(self.bounds, (tuple, list, np.ndarray)) else [self.bounds]
        if len(bounds) == 0 or any(not hasattr(bound, "name") for bound in bounds):
            raise ValueError("bounds must contain MEALPY variables")
        names = [b.name for b in bounds]
        if len(names) != len(set(names)) or set(names).intersection(params):
            raise ValueError("Each parameter must appear once across bounds and model_params")
        allowed = set(model_class().get_params()) - {"seed"}
        unknown = (set(names) | set(params)) - allowed
        if unknown:
            raise ValueError(f"Invalid model parameters {sorted(unknown)}. Set seed on DfoTuneCfn only.")

        X, y = training_data(X, y, classification)
        if validation_data is None:
            search_X, search_y = X, y
            folds = _folds(self.cv, X, y, classification, seed, groups)
        else:
            if groups is not None:
                raise ValueError("Cannot combine groups and validation_data")
            X_val, y_val = training_data(
                *validation_data, classification=classification, require_two_classes=False
            )
            if X.shape[1:] != X_val.shape[1:] or y.shape[1:] != y_val.shape[1:]:
                raise ValueError("Training and validation dimensions do not match")
            if classification and not np.isin(y_val, np.unique(y)).all():
                raise ValueError("Unknown class in validation_data")
            search_X = np.concatenate((X, X_val))
            search_y = np.concatenate((y, y_val))
            folds = ((np.arange(len(X)), np.arange(len(X), len(search_X))),)

        # The same fold gets the same initialization across all candidates.
        streams = np.random.SeedSequence(seed).spawn(len(folds))
        fold_seeds = tuple(int(stream.generate_state(1)[0]) for stream in streams)
        problem = HyperparameterProblem(
            bounds=bounds,
            minmax=metrics[metric],
            X=search_X,
            y=search_y,
            model_class=model_class,
            model_params=params,
            metric=metric,
            folds=folds,
            fold_seeds=fold_seeds,
            log_to="console" if self.verbose else None,
        )
        optimizer = make_optimizer(self.optimizer, self.optimizer_paras, default_epochs=500)
        best = solve(optimizer, problem, seed, self.mode, self.n_workers)
        chosen = problem.decode_solution(best.solution)
        estimator = model_class(**params, **chosen, seed=seed).fit(X, y)
        self.best_estimator_ = self.best_estimator = estimator
        self.best_params_ = self.best_params = chosen
        self.best_score_ = float(best.target.fitness)
        self.cv_splits_, self.fold_seeds_ = folds, fold_seeds
        self.problem, self.optimizer_ = problem, optimizer
        self.scoring_, self.minmax = metric, metrics[metric]
        self.loss_train = np.asarray(optimizer.history.list_global_best_fit)
        return self

    def predict(self, X, return_prob=False):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.predict(X, return_prob=return_prob)

    def predict_proba(self, X):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.predict_proba(X)

    def score(self, X, y, method=None):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.score(X, y, method)

    def scores(self, X, y, list_methods=None):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.scores(X, y, list_methods)

    def evaluate(self, y_true, y_pred, list_metrics=None):
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_.evaluate(y_true, y_pred, list_metrics)

    def save_convergence(self, save_path="history", filename="convergence.csv"):
        self.save_training_loss(save_path, filename)

    save_performance_metrics = Persistence.save_evaluation_metrics

    def save_model(self, save_path="history", filename="network.pkl"):
        super().save_model(save_path, filename)

    @staticmethod
    def load_model(load_path="history", filename="network.pkl"):
        return Persistence.load_model(load_path, filename)
