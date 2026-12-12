"""Classification and regression scores computed from basic arithmetic."""

from math import sqrt


def accuracy(y_true, y_pred):
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Nonempty label vectors of equal length are required.")
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def confusion_matrix(y_true, y_pred, labels=None):
    if len(y_true) != len(y_pred):
        raise ValueError("Label vectors must have equal lengths.")

    classes = sorted(set(y_true) | set(y_pred)) if labels is None else list(labels)
    if len(set(classes)) != len(classes):
        raise ValueError("Class labels must be distinct.")
    indices = {label: i for i, label in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    for actual, predicted in zip(y_true, y_pred):
        if actual not in indices or predicted not in indices:
            raise ValueError("Observation or prediction outside the class list.")
        matrix[indices[actual]][indices[predicted]] += 1
    return classes, matrix


def precision_recall_f1(y_true, y_pred, positive_label=1):
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Nonempty label vectors of equal length are required.")

    tp = sum(a == positive_label and b == positive_label
             for a, b in zip(y_true, y_pred))
    fp = sum(a != positive_label and b == positive_label
             for a, b in zip(y_true, y_pred))
    fn = sum(a == positive_label and b != positive_label
             for a, b in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def roc_auc(y_true, scores, positive_label=1):
    """Compute rank-based AUC, assigning half credit to tied scores."""
    if len(y_true) != len(scores) or not scores:
        raise ValueError("Nonempty label and score vectors must have equal lengths.")

    positive_scores = [s for label, s in zip(y_true, scores)
                       if label == positive_label]
    negative_scores = [s for label, s in zip(y_true, scores)
                       if label != positive_label]
    if not positive_scores or not negative_scores:
        raise ValueError("ROC AUC requires observations from both classes.")

    wins = sum((p > n) + 0.5 * (p == n)
               for p in positive_scores for n in negative_scores)
    return wins / (len(positive_scores) * len(negative_scores))


def regression_metrics(y_true, y_pred):
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Nonempty regression vectors of equal length are required.")

    count = len(y_true)
    squared_error = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    absolute_error = sum(abs(a - b) for a, b in zip(y_true, y_pred))
    mean = sum(y_true) / count
    total_variance = sum((v - mean) ** 2 for v in y_true)

    return {
        "rmse": sqrt(squared_error / count),
        "mae": absolute_error / count,
        "r2": 1 - squared_error / total_variance if total_variance > 0
        else float("nan"),
    }
