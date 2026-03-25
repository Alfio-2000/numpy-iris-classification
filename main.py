from src.data_loading import load_iris, get_feature_names
from src.preprocessing import standardize_features, check_standardization
from src.statistics import (
    compute_dataset_statistics,
    compute_class_statistics,
    build_class_mean_matrix,
)
from src.feature_selection import find_best_feature
from src.classifier import (
    compute_thresholds,
    predict_with_thresholds,
    map_predictions_to_labels,
)
from src.evaluation import compute_accuracy


def main():
    # Load data
    X, y = load_iris("data/raw/iris.csv")
    feature_names = get_feature_names()

    # Dataset statistics
    mean, std = compute_dataset_statistics(X)
    print("Dataset statistics:")
    for name, m, s in zip(feature_names, mean, std):
        print(f"{name}: mean={m:.2f}, std={s:.2f}")

    # Class-wise statistics
    classes, class_means, class_stds = compute_class_statistics(X, y)
    print("\nClass-wise statistics:")
    for c in classes:
        print(f"{c}")
        print(f"  mean = {class_means[c]}")
        print(f"  std  = {class_stds[c]}")

    # Standardization
    Z, mu, sigma = standardize_features(X)
    is_standardized = check_standardization(Z)
    print("\nStandardization check:")
    print(f"Standardization correct: {is_standardized}")

    # Feature selection
    classes, mean_matrix = build_class_mean_matrix(X, y)
    best_feature, min_differences, class_pairs, diff_pairs = find_best_feature(mean_matrix)

    print("\nFeature selection:")
    print(f"Minimum pairwise mean differences: {min_differences}")
    print(f"Best feature index: {best_feature}")
    print(f"Best feature name: {feature_names[best_feature]}")

    # Threshold classifier
    t1, t2, order, sorted_means = compute_thresholds(mean_matrix, best_feature)
    print("\nThresholds:")
    print(f"Sorted class means: {sorted_means}")
    print(f"t1 = {t1:.2f}, t2 = {t2:.2f}")

    selected_feature_values = X[:, best_feature]
    prediction_indices = predict_with_thresholds(selected_feature_values, t1, t2)
    y_pred = map_predictions_to_labels(prediction_indices, classes, order)

    # Evaluation
    accuracy = compute_accuracy(y, y_pred)
    print("\nEvaluation:")
    print(f"Classification accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()