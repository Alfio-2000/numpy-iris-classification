import numpy as np


def compute_dataset_statistics(X: np.ndarray):
    """
    Compute column-wise mean and standard deviation.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.

    Returns
    -------
    mean : np.ndarray
        Column-wise means.
    std : np.ndarray
        Column-wise standard deviations.
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    return mean, std


def compute_class_statistics(X: np.ndarray, y: np.ndarray):
    """
    Compute class-wise mean and standard deviation for each feature.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Label vector.

    Returns
    -------
    classes : np.ndarray
        Sorted unique class labels.
    class_means : dict
        Dictionary {class_label: mean_vector}.
    class_stds : dict
        Dictionary {class_label: std_vector}.
    """
    classes = np.unique(y)
    class_means = {}
    class_stds = {}

    for c in classes:
        class_means[c] = X[y == c].mean(axis=0)
        class_stds[c] = X[y == c].std(axis=0)

    return classes, class_means, class_stds


def build_class_mean_matrix(X: np.ndarray, y: np.ndarray):
    """
    Build a matrix of shape (n_classes, n_features) containing
    the class-wise mean of each feature.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Label vector.

    Returns
    -------
    classes : np.ndarray
        Sorted unique class labels.
    mean_matrix : np.ndarray
        Matrix of class means.
    """
    classes = np.unique(y)
    means = []

    for c in classes:
        means.append(X[y == c].mean(axis=0))

    mean_matrix = np.vstack(means)
    return classes, mean_matrix