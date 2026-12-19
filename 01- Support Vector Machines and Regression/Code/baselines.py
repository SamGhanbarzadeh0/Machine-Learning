"""Least-squares linear classifier fitted by Gaussian elimination."""


from math import isfinite
from numbers import Real


def _gaussian_elimination(A, rhs):
    n = len(rhs)
    matrix = [list(map(float, row)) + [float(rhs[i])]
              for i, row in enumerate(A)]
    if len(matrix) != n or any(len(row) != n + 1 for row in matrix):
        raise ValueError("A square system is required.")

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(matrix[row][col]))
        if abs(matrix[pivot][col]) < 1e-12:
            raise ValueError("Singular normal equations; use regularization.")
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]

        divisor = matrix[col][col]
        for j in range(col, n + 1):
            matrix[col][j] /= divisor
        for i in range(n):
            if i == col:
                continue
            multiplier = matrix[i][col]
            for j in range(col, n + 1):
                matrix[i][j] -= multiplier * matrix[col][j]
    return [matrix[i][-1] for i in range(n)]


class LeastSquaresLinearClassifier:
    """Fit a linear discriminator by regularized normal equations."""

    def __init__(self, ridge=1e-8):
        if not isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be nonnegative.")
        self.ridge = ridge

    def fit(self, X, y):
        X = [tuple(map(float, row)) for row in X]
        if any(not isfinite(v) for row in X for v in row):
            raise ValueError("Features must be finite.")
        if any(label is None or (isinstance(label, Real) and not isfinite(label))
               for label in y):
            raise ValueError("Labels must be finite.")
        classes = sorted(set(y))
        if len(classes) != 2 or not X or not X[0] or len(X) != len(y):
            raise ValueError("Exactly two labels and paired samples are required.")

        n = len(X[0]) + 1
        matrix = [[0.0] * n for _ in range(n)]
        rhs = [0.0] * n
        for sample, label in zip(X, y):
            if len(sample) != n - 1:
                raise ValueError("Inconsistent feature dimensions.")
            features = [1.0] + list(sample)
            target = 1.0 if label == classes[1] else -1.0
            for i in range(n):
                rhs[i] += features[i] * target
                for j in range(n):
                    matrix[i][j] += features[i] * features[j]
        for i in range(1, n):
            matrix[i][i] += self.ridge

        self.intercept_, *self.coef_ = _gaussian_elimination(matrix, rhs)
        self.classes_ = tuple(classes)
        return self

    def decision_function(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Fit the classifier before predicting.")
        X = [tuple(map(float, row)) for row in X]
        if any(len(row) != len(self.coef_) for row in X):
            raise ValueError("Test feature dimension differs from training.")
        if any(not isfinite(v) for row in X for v in row):
            raise ValueError("Features must be finite.")
        return [
            self.intercept_ + sum(w * value for w, value in zip(self.coef_, sample))
            for sample in X
        ]

    def predict(self, X):
        return [
            self.classes_[1] if score >= 0 else self.classes_[0]
            for score in self.decision_function(X)
        ]
