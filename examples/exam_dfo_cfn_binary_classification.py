"""Train a cascade for binary classification with DfoCfnClassifier."""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from deforce import DfoCfnClassifier


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    model = DfoCfnClassifier(
        hidden_size=(12, 6),
        act1_name=("tanh", "relu"),
        seed=42,
        verbose=False,
        obj_name="AUC",
        optimizer="OriginalWOA",
        optimizer_paras={"epoch": 10, "pop_size": 15},
    )
    model.fit(X_train, y_train)
    print("Classes", model.classes_)
    print("First sample", model.predict_proba(X_test[:1]))
    print(model.scores(X_test, y_test, ("AS", "BAS", "F1S", "AUC", "CEL")))


if __name__ == "__main__":
    main()
