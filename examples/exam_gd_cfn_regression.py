"""Train a cascade for regression with CfnRegressor."""

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from deforce import CfnRegressor


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    target = StandardScaler().fit(y_train[:, None])
    y_train = target.transform(y_train[:, None])
    model = CfnRegressor(
        hidden_size=(12, 6),
        act1_name=("tanh", "relu"),
        seed=42,
        verbose=False,
        obj_name="MSE",
        optimizer="Adam",
        optimizer_paras={"lr": 0.01},
        max_epochs=30,
        transformer=StandardScaler(),
    )
    model.fit(X_train, y_train)
    prediction = target.inverse_transform(model.predict(X_test))
    print(model.evaluate(y_test, prediction, ("RMSE", "MAE", "R2", "WAPE")))


if __name__ == "__main__":
    main()
