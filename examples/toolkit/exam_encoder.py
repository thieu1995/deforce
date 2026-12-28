"""Learn label codes on the training set and reuse them on the test set."""

from deforce import Data


def main():
    encoded, encoder = Data.encode_label(["red", "blue", "blue"])
    print(encoded)
    print(encoder.transform(["red"]))
    print(encoder.inverse_transform(encoded))


if __name__ == "__main__":
    main()
