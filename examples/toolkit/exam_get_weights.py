"""Get weights with a fitted NumPy cascade."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from deforce import DfoCfnClassifier


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X_train)
    X_test = scaler.transform(X_test)
    model = DfoCfnClassifier(
        hidden_size=(6, 3), optimizer_paras={"epoch": 5, "pop_size": 10}, verbose=False, seed=42
    )
    model.fit(scaler.transform(X_train), y_train)
    for layer, weights in model.network.get_weights().items():
        print(layer, weights.shape)
    print("Total parameters", model.network.get_weights_size())


if __name__ == "__main__":
    main()
