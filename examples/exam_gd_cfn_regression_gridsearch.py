"""Select the smallest validation error without fitting scalers on validation data."""

from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

from deforce import CfnRegressor


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = CfnRegressor(max_epochs=12, optimizer="Adam", transformer=StandardScaler(), seed=42)
    estimator = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    search = GridSearchCV(
        estimator,
        {"regressor__hidden_size": [8, (16, 8)], "regressor__act1_name": ["tanh", "relu"]},
        cv=3,
        scoring="neg_mean_squared_error",
        error_score="raise",
    )
    search.fit(X_train, y_train)
    print("Best parameters", search.best_params_)
    print("Validation MSE", -search.best_score_)
    print(model.evaluate(y_test, search.predict(X_test), ["R2", "RMSE"]))


if __name__ == "__main__":
    main()
