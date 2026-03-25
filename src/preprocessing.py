import numpy as np


TOLERANCE = 1e-8


def standardize_features(X: np.ndarray):
    """
    Standardize each feature column:
    Z = (X - mean) / std

    Parameters
    ----------
    X : np.ndarray
        Input feature matrix.

    Returns
    -------
    Z : np.ndarray
        Standardized feature matrix.
    mean : np.ndarray
        Column-wise means.
    std : np.ndarray
        Column-wise standard deviations.
    """
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    Z = (X - mean) / std
    return Z, mean, std


def check_standardization(Z: np.ndarray, tolerance: float = TOLERANCE):
    """
    Check whether the standardized matrix has mean approximately 0
    and standard deviation approximately 1 for each feature.

    Parameters
    ----------
    Z : np.ndarray
        Standardized matrix.
    tolerance : float
        Numerical tolerance.

    Returns
    -------
    bool
        True if standardization is correct, False otherwise.
    """
    mean_ok = np.all(np.abs(Z.mean(axis=0)) < tolerance)
    std_ok = np.all(np.abs(Z.std(axis=0) - 1) < tolerance)
    return mean_ok and std_ok