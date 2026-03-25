import numpy as np


def compute_thresholds(mean_matrix: np.ndarray, best_feature: int):
    """
    Compute the two thresholds used to separate the three classes
    along the selected feature.

    Parameters
    ----------
    mean_matrix : np.ndarray
        Matrix of class means.
    best_feature : int
        Index of the selected feature.

    Returns
    -------
    t1 : float
        First threshold.
    t2 : float
        Second threshold.
    order : np.ndarray
        Indices that sort the class means on the selected feature.
    sorted_means : np.ndarray
        Sorted class means for the selected feature.
    """
    feature_means = mean_matrix[:, best_feature]
    order = np.argsort(feature_means)
    sorted_means = feature_means[order]

    t1 = 0.5 * (sorted_means[0] + sorted_means[1])
    t2 = 0.5 * (sorted_means[1] + sorted_means[2])

    return t1, t2, order, sorted_means


def predict_with_thresholds(feature_values: np.ndarray, t1: float, t2: float):
    """
    Predict class indices using two thresholds.

    Parameters
    ----------
    feature_values : np.ndarray
        Values of the selected feature for all samples.
    t1 : float
        First threshold.
    t2 : float
        Second threshold.

    Returns
    -------
    np.ndarray
        Predicted class indices in {0, 1, 2}.
    """
    return np.where(feature_values < t1, 0,
           np.where(feature_values < t2, 1, 2))


def map_predictions_to_labels(predictions: np.ndarray, classes: np.ndarray, order: np.ndarray):
    """
    Convert predicted class indices into class labels.

    Parameters
    ----------
    predictions : np.ndarray
        Predicted indices in {0,1,2}.
    classes : np.ndarray
        Original class labels.
    order : np.ndarray
        Sorting order of class means on the selected feature.

    Returns
    -------
    np.ndarray
        Predicted class labels.
    """
    classes_sorted = classes[order]
    return classes_sorted[predictions]