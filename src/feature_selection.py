import numpy as np
from itertools import combinations


def find_best_feature(mean_matrix: np.ndarray):
    """
    Select the best feature according to the criterion used in the notebook:
    for each feature, compute all pairwise class mean differences,
    then keep the minimum difference across pairs.
    The best feature is the one maximizing this minimum separation.

    Parameters
    ----------
    mean_matrix : np.ndarray
        Matrix of shape (n_classes, n_features), where each row is the
        mean vector of a class.

    Returns
    -------
    best_feature : int
        Index of the selected feature.
    min_differences : np.ndarray
        Minimum pairwise class-mean difference for each feature.
    class_pairs : np.ndarray
        Indices of compared class pairs.
    diff_pairs : np.ndarray
        Pairwise absolute differences for each feature.
    """
    n_classes = mean_matrix.shape[0]
    class_pairs = np.array(list(combinations(range(n_classes), 2)))

    diff_pairs = np.abs(
        mean_matrix[class_pairs[:, 0], :] - mean_matrix[class_pairs[:, 1], :]
    )

    min_differences = np.min(diff_pairs, axis=0)
    best_feature = int(np.argmax(min_differences))

    return best_feature, min_differences, class_pairs, diff_pairs