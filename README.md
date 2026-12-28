# deforce

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/deforce?logo=github&color=yellow)](https://github.com/thieu1995/deforce/releases)
[![GitHub release date](https://img.shields.io/github/release-date/thieu1995/deforce.svg)](https://github.com/thieu1995/deforce/releases/latest)
[![PyPI version](https://img.shields.io/pypi/v/deforce.svg?logo=pypi&logoColor=white)](https://pypi.org/project/deforce/)
[![Wheel](https://img.shields.io/pypi/wheel/deforce.svg)](https://pypi.org/project/deforce/#files)
[![PyPI status](https://img.shields.io/pypi/status/deforce.svg)](https://pypi.org/project/deforce/)

[![Python versions](https://img.shields.io/pypi/pyversions/deforce?logo=python&logoColor=white)](https://pypi.org/project/deforce/#metadata)
[![Monthly PyPI downloads](https://img.shields.io/pypi/dm/deforce.svg)](https://pypistats.org/packages/deforce)
[![Total downloads](https://static.pepy.tech/badge/deforce)](https://pepy.tech/projects/deforce)
[![CI](https://github.com/thieu1995/deforce/actions/workflows/publish-package.yaml/badge.svg)](https://github.com/thieu1995/deforce/actions/workflows/publish-package.yaml)
[![Documentation](https://readthedocs.org/projects/deforce/badge/?version=latest)](https://deforce.readthedocs.io/en/latest/)

[![Chat on Telegram](https://img.shields.io/badge/Chat-on%20Telegram-blue?logo=telegram)](https://t.me/+fRVCJGuGJg1mNDg1)
[![GitHub contributors](https://img.shields.io/github/contributors/thieu1995/deforce.svg)](https://github.com/thieu1995/deforce/graphs/contributors)
[![PRs welcome](https://img.shields.io/badge/PR-Welcome-%23FF8300.svg)](https://git-scm.com/book/en/v2/GitHub-Contributing-to-a-Project)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10935437.svg)](https://doi.org/10.5281/zenodo.10935437)
[![GPLv3](https://img.shields.io/badge/license-GPLv3-blue)](https://github.com/thieu1995/deforce/blob/main/LICENSE)

Train **cascade forward neural networks** for regression and classification with PyTorch or NumPy.
Each hidden layer receives the original input and the outputs of **all** earlier hidden layers.
The output layer also sees every one of these features.

| Goal | Estimator | Training |
| --- | --- | --- |
| Predict one or more continuous targets | `CfnRegressor` | PyTorch gradients |
| Predict binary or multiclass labels | `CfnClassifier` | PyTorch gradients |
| Optimize regression weights directly | `DfoCfnRegressor` | NumPy and MEALPY |
| Optimize classifier weights directly | `DfoCfnClassifier` | NumPy and MEALPY |
| Search PyTorch architectures and training parameters | `DfoTuneCfn` | MEALPY with cross-validation or a validation set |

## 📦 Installation

```sh
python -m pip install deforce
```

Use Python 3.8 or newer with a compatible PyTorch build. Pip installs
[MEALPY](https://pypi.org/project/mealpy/) 3.1.0+, [PerMetrics](https://pypi.org/project/permetrics/) 2.2.0+
and the other required libraries.

## 🧠 Build a deep cascade

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from deforce import CfnClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
model = CfnClassifier(
    hidden_size=(32, 16, 8),
    act1_name=("relu", "tanh", "relu"),
    transformer=StandardScaler(),
    optimizer="Adam",
    optimizer_paras={"lr": 0.01},
    max_epochs=30,
    seed=42,
)
model.fit(X_train, y_train)

new_flowers = [[5.1, 3.4, 1.5, 0.2], [6.8, 3.0, 5.5, 2.1]]
print(model.predict(new_flowers))
print(model.classes_, model.predict_proba(new_flowers))
```

With four input features the three hidden layers read 4, 36 and 52 features.
The output layer reads 60. Use `hidden_size=32` for a single hidden layer or
`act1_name="tanh"` to share the same activation across layers. `act2_name` controls
the output. Regression defaults to a linear output. Classifiers return normalized
probabilities in `classes_` order.

## 🔎 Tune depth and width

Continue with the split above. Select a model by cross-validation on the training data,
then use the test set once to estimate how well the selected model generalizes.

```python
from mealpy import SequenceVar, StringVar
from deforce import DfoTuneCfn

search = DfoTuneCfn(
    problem_type="classification",
    bounds=[
        SequenceVar(valid_sets=[(8,), (16, 8), (16, 8, 4)], name="hidden_size"),
        StringVar(valid_sets=("tanh", "relu"), name="act1_name"),
    ],
    model_params={"transformer": StandardScaler(), "max_epochs": 10, "optimizer": "Adam"},
    cv=3,
    scoring="BAS",
    optimizer="OriginalWOA",
    optimizer_paras={"epoch": 2, "pop_size": 5},
    verbose=False,
    seed=42,
)
search.fit(X_train, y_train)
print(search.best_params_, search.best_score_)
print(search.scores(X_test, y_test, ["AS", "BAS", "CEL"]))
```

- **Validation** uses shuffled stratified folds for classification and shuffled K-fold for regression.
  Use `fit(X_train, y_train, validation_data=(X_val, y_val))` for a fixed validation set.
  The selected model is refitted on `X_train, y_train`. The test set stays outside `fit`.
- **Reproducibility** requires fixing the split, seed, optimizer, mode and software environment.
  Each candidate gets a fresh model and transformer per fold. `cv_splits_` and `fold_seeds_` record the choices.
- **Parallel execution** uses `mode="thread"` or `mode="process"` with `n_workers=2`.
  Use `if __name__ == "__main__":` in a script for process mode. Compare parallel runs
  with `mode="swarm"`. The default `"single"` can update candidates in a different order.
- **Scoring** defaults to R² for regression and accuracy for classification.
  Use `model.score(X, y, method="RMSE")` for error in target units. In scikit-learn
  searches use `scoring="neg_mean_squared_error"` to minimize MSE.

## 📚 More examples

- [Train a regression model with MEALPY](https://github.com/thieu1995/deforce/blob/main/examples/exam_dfo_cfn_regression.py)
- [Choose a validation strategy and reproduce a search](https://deforce.readthedocs.io/en/latest/pages/tuning.html)
- [Browse all examples](https://github.com/thieu1995/deforce/tree/main/examples) · [API reference](https://deforce.readthedocs.io/en/latest/pages/deforce.html)


## 📚 Citation

Please cite the [deforce paper](https://doi.org/10.1016/j.simpa.2024.100675)
and the [software archive](https://doi.org/10.5281/zenodo.10935437).
For an applied example, see the [study of dynamic Poisson’s ratio](https://pubmed.ncbi.nlm.nih.gov/37422566/).

```bibtex
@article{van2024deforce,
  title={deforce: Derivative-free algorithms for optimizing Cascade Forward Neural Networks},
  author={Van Thieu, Nguyen and Nguyen, Hoang and Garg, Harish and Sirbiladze, Gia},
  journal={Software Impacts},
  volume={21},
  pages={100675},
  year={2024},
  publisher={Elsevier},
  doi={10.1016/j.simpa.2024.100675},
  url={https://doi.org/10.1016/j.simpa.2024.100675}
}

@software{thieu_deforce_2024,
  author = {Van Thieu, Nguyen},
  title = {{deforce: Derivative-Free Algorithms for Optimizing Cascade Forward Neural Networks}},
  url = {https://github.com/thieu1995/deforce},
  doi = {10.5281/zenodo.10935437},
  year = {2024}
}

@article{van2023mealpy,
  title={MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal={Journal of Systems Architecture},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.sysarc.2023.102871}
}
```
