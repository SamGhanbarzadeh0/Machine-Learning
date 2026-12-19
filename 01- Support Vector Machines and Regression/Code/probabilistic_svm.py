"""Calibration of binary SVM scores and pairwise class probabilities."""

import numpy as np


def sigmoid(z):
    """Evaluate the logistic function without exponential overflow."""
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))


def _scores(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Scores must be a nonempty finite vector")
    return scores


def _binary_data(scores, y):
    scores = _scores(scores)
    y = np.asarray(y)
    if y.shape != scores.shape:
        raise ValueError("Labels must match the scores")
    try:
        classes = np.unique(y)
    except TypeError as exc:
        raise ValueError("Labels must contain both 0 and 1") from exc
    if not np.array_equal(classes, [0, 1]):
        raise ValueError("Labels must contain both 0 and 1")
    return scores, y.astype(float)


class PlattScaling:
    """Fit a sigmoid to decision scores with labels in {0, 1}."""

    def __init__(self, tol=1e-9, max_iter=100):
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, scores, y):
        scores, y = _binary_data(scores, y)
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("Tolerance must be positive and finite")
        if isinstance(self.max_iter, (bool, np.bool_)):
            raise ValueError("Invalid iteration limit")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError("Invalid iteration limit")
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
        mean = scores.mean()
        scale = scores.std()
        if scale == 0:
            scale = 1.0
        x = (scores - mean) / scale
        Z = np.column_stack((x, np.ones(len(x))))
        b = np.log(t.mean() / (1 - t.mean()))
        theta = np.array([0.0, b])
        for i in range(self.max_iter + 1):
            z = Z @ theta
            p = sigmoid(z)
            grad = Z.T @ (p - t) / len(t)
            if np.linalg.norm(grad, ord=np.inf) <= self.tol:
                break
            if i == self.max_iter:
                raise RuntimeError("Platt scaling did not converge")
            h = p * sigmoid(-z)
            H = Z.T @ (h[:, None] * Z) / len(t)
            # damping stabilizes the Newton system when curvature is small
            H += 1e-12 * np.eye(2)
            step = np.linalg.solve(H, grad)
            loss = np.mean(np.logaddexp(0.0, z) - t * z)
            rate = 1.0
            # backtracking keeps the logistic loss decreasing
            while rate >= 2.0 ** -40:
                candidate = theta - rate * step
                z_new = Z @ candidate
                new_loss = np.mean(np.logaddexp(0.0, z_new) - t * z_new)
                if new_loss <= loss - 1e-4 * rate * (grad @ step) + 1e-15:
                    theta = candidate
                    break
                rate *= 0.5
            else:
                raise RuntimeError("Platt scaling line search failed")
        self.mean_ = mean
        self.scale_ = scale
        self.slope_ = theta[0] / scale
        self.intercept_ = theta[1] - self.slope_ * mean
        self.theta_ = theta
        self.n_iter_ = i
        self.gradient_norm_ = float(np.linalg.norm(grad, ord=np.inf))
        return self

    def predict(self, scores):
        if not hasattr(self, "theta_"):
            raise RuntimeError("Fit the calibrator before prediction")
        x = (_scores(scores) - self.mean_) / self.scale_
        return sigmoid(self.theta_[0] * x + self.theta_[1])


class IsotonicCalibration:
    """Fit a nondecreasing probability map with labels in {0, 1}."""

    def fit(self, scores, y):
        scores, y = _binary_data(scores, y)
        x, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
        sums = np.bincount(inverse, weights=y)
        blocks = []
        for i, (total, count) in enumerate(zip(sums, counts)):
            blocks.append([i, i + 1, total, count])
            while len(blocks) > 1:
                left, right = blocks[-2:]
                if left[2] / left[3] <= right[2] / right[3]:
                    break
                blocks[-2:] = [[left[0], right[1], left[2] + right[2], left[3] + right[3]]]
        fitted = np.empty(len(x))
        for start, stop, total, count in blocks:
            fitted[start:stop] = total / count
        self.thresholds_ = x
        self.values_ = fitted
        return self

    def predict(self, scores):
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("Fit the calibrator before prediction")
        return np.interp(_scores(scores), self.thresholds_, self.values_)


def pairwise_coupling(r):
    """Recover class probabilities from complementary pairwise probabilities."""
    r = np.asarray(r, dtype=float)
    if r.ndim != 2 or r.shape[0] != r.shape[1] or len(r) < 2:
        raise ValueError("Pairwise probabilities require a square matrix")
    k = len(r)
    mask = ~np.eye(k, dtype=bool)
    if not np.isfinite(r).all() or np.any((r[mask] < 0) | (r[mask] > 1)):
        raise ValueError("Pairwise probabilities must be finite and in [0, 1]")
    if not np.allclose((r + r.T)[mask], 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("Opposite pairwise probabilities must sum to one")
    r = np.clip(r, 1e-7, 1 - 1e-7)
    np.fill_diagonal(r, 0.0)
    Q = -r * r.T
    np.fill_diagonal(Q, np.sum(r.T ** 2, axis=1))
    # the equality constraint also fixes the scale when Q is singular
    A = np.ones((k + 1, k + 1))
    A[:k, :k] = Q
    A[k, k] = 0.0
    rhs = np.zeros(k + 1)
    rhs[k] = 1.0
    p = np.linalg.solve(A, rhs)[:k]
    if p.min() < -1e-10:
        raise RuntimeError("Negative coupled probability")
    p = np.maximum(p, 0.0)
    return p / p.sum()
