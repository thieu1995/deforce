"""Tune a cascade for binary classification with DfoTuneCfn."""

from mealpy import SequenceVar, StringVar
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from deforce import DfoTuneCfn


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    bounds = [
        SequenceVar(valid_sets=[(8,), (16, 8), (16, 8, 4)], name="hidden_size"),
        StringVar(valid_sets=("tanh", "relu"), name="act1_name"),
    ]
    # Each candidate fits its own scaler on the training rows of each fold.
    fixed = {
        "transformer": StandardScaler(),
        "optimizer": "Adam",
        "optimizer_paras": {"lr": 0.02},
        "max_epochs": 8,
        "batch_size": 32,
    }
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )
    search = DfoTuneCfn(
        problem_type="classification",
        bounds=bounds,
        scoring="CEL",
        cv=3,
        seed=42,
        verbose=False,
        model_params=fixed,
        optimizer_paras={"epoch": 2, "pop_size": 5},
        mode="single",
    )
    search.fit(X_train, y_train, validation_data=(X_val, y_val))
    print("Selected parameters", search.best_params_)
    print("Validation score", search.best_score_)
    print("Held-out test metrics", search.scores(X_test, y_test, ("AS", "BAS", "F1S", "AUC", "CEL")))


if __name__ == "__main__":
    main()
