"""Chain invertible transforms for features with negative values."""

import numpy as np

from deforce import Data


def main():
    X = np.array([[1.0, -2.0, 2.0], [-2.0, 1.0, 3.0], [4.0, 1.0, -2.0]])
    scaled, transformer = Data.scale(
        X, scaling_methods=("yeo-johnson", "standard"), list_dict_paras=({"lmbda": 1.2}, None)
    )
    print(scaled)
    np.testing.assert_allclose(transformer.inverse_transform(scaled), X)


if __name__ == "__main__":
    main()
