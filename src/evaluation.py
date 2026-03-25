import numpy as np


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Compute classification accuracy.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred : np.ndarray
        Predicted labels.

    Returns
    -------
    float
        Accuracy.
    """
    return np.mean(y_true == y_pred)