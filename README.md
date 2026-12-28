# deforce

[![PyPI](https://img.shields.io/pypi/v/deforce?logo=pypi&logoColor=white)](https://pypi.org/project/deforce/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/thieu1995/deforce/actions/workflows/publish-package.yaml/badge.svg)](https://github.com/thieu1995/deforce/actions/workflows/publish-package.yaml)
[![Documentation](https://readthedocs.org/projects/deforce/badge/?version=latest)](https://deforce.readthedocs.io/en/latest/)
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

Install the [published release](https://pypi.org/project/deforce/) with `python -m pip install deforce`.
The examples below use **1.1.0**. To try the development version before release, run

```sh
git clone --branch dev/1.1.0 https://github.com/thieu1995/deforce.git
cd deforce
python -m pip install -e ".[dev]"
```

Requires Python 3.8 or newer, [MEALPY](https://pypi.org/project/mealpy/) 3.1.0 or newer,
[PerMetrics](https://pypi.org/project/permetrics/) 2.2.0 or newer, torch, NumPy, SciPy, pandas and scikit-learn.
Use a Python version with PyTorch wheels for your platform.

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
print(model.scores(X_test, y_test, ["AS", "F1S", "CEL", "AUC"]))
print(model.classes_, model.predict_proba(X_test[:1]))
```

With four input features the three hidden layers read 4, 36 and 52 features.
The output layer reads 60. Use `hidden_size=32` for a single hidden layer or
`act1_name="tanh"` to share the same activation across layers. `act2_name` controls
the output. Regression defaults to a linear output. Classifiers return normalized
probabilities in `classes_` order.

## 🔎 Tune depth and width

Run this block after the imports and split above. For an unbiased comparison, reserve the
test set until you have selected the final model.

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

## 🧪 Examples and development

Explore the [standalone examples](https://github.com/thieu1995/deforce/tree/main/examples),
[documentation](https://deforce.readthedocs.io/en/latest/), [change log](https://github.com/thieu1995/deforce/blob/main/ChangeLog.md)
and [issue tracker](https://github.com/thieu1995/deforce/issues).
From an editable checkout, run

```sh
python examples/exam_dfo_cfn_regression.py
python examples/tuner/exam_dfo_tune_cfn_multi_class_classification.py
python -m pytest
ruff check deforce tests examples
ruff format --check deforce tests examples
python -m pip install -r docs/requirements.txt
sphinx-build -W -b html docs/source docs/build/html
python docs/check_links.py
```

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
