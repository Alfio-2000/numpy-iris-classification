import numpy as np


def load_iris(path: str = "data/raw/iris.csv"):
    """
    Load the Iris dataset from a CSV file.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    X : np.ndarray
        Feature matrix of shape (n_samples, 4).
    y : np.ndarray
        Label vector of shape (n_samples,).
    """
    X = np.genfromtxt(path, delimiter=",", usecols=(0, 1, 2, 3), dtype=float)
    y = np.genfromtxt(path, delimiter=",", usecols=4, dtype=str)
    return X, y


def get_feature_names():
    """
    Return the Iris feature names.
    """
    return np.array([
        "Sepal length",
        "Sepal width",
        "Petal length",
        "Petal width",
    ])