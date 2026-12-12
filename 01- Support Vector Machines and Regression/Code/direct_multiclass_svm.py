"""Joint multiclass margins and weighted binary support vector machines."""

import numpy as np

from kernels import kernel_matrix, check_kernel
from svm_utils import check_solver, prediction_matrix, check_labels


def _sample_caps(y, C, class_weight, sample_weight):
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be positive and finite.")
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float).copy()
    if weights.shape != y.shape:
        raise ValueError("Expected one weight per observation.")
    if class_weight is not None:
        weights *= np.array([class_weight.get(label, 1.0) for label in y])
    caps = C * weights
    if not np.isfinite(caps).all() or np.any(caps <= 0):
        raise ValueError("Effective penalties must be positive and finite.")
    return caps


def _simplex(v, mass):
    v = v - v.max()
    u = np.sort(v)[::-1]
    t = (np.cumsum(u) - mass) / np.arange(1, len(u) + 1)
    return np.maximum(v - t[u > t][-1], 0)


def _data(X, y):
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if X.ndim != 2 or not X.size or y.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError("Expected finite features and one label per observation.")
    check_labels(y)
    classes, labels = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("At least two classes are required.")
    return X, y, classes, labels


class CrammerSingerSVM:
    """Linear joint margin model with a penalized intercept."""

    def __init__(self, C=1.0, tol=1e-8, max_iter=20000):
        self.C = C
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y, class_weight=None, sample_weight=None, cost=None):
        X, y, classes, labels = _data(X, y)
        self.classes_ = classes
        n, k = len(X), len(self.classes_)
        caps = _sample_caps(y, self.C, class_weight, sample_weight)
        L = 1 - np.eye(k) if cost is None else np.asarray(cost, dtype=float)
        if (L.shape != (k, k) or not np.isfinite(L).all()
                or np.any(L < 0) or np.any(L.diagonal() != 0)):
            raise ValueError("Cost must be nonnegative with a zero diagonal.")
        check_solver(self.tol, self.max_iter)
        Z = np.column_stack((X, np.ones(n)))
        q = np.sum(Z * Z, axis=1)
        A = np.zeros((n, k))
        W = np.zeros((Z.shape[1], k))
        D = L[labels]
        vertices = caps[:, None] * np.eye(k)[labels]
        rows = np.arange(n)
        trace = []
        for epoch in range(1, self.max_iter + 1):
            for i in range(n):
                vertex = vertices[i]
                g = Z[i] @ W + D[i]
                # each row is a translated simplex of feasible multipliers
                a = vertex - _simplex(vertex - A[i] + g / q[i], caps[i])
                W += np.outer(Z[i], a - A[i])
                A[i] = a
            if epoch == 1 or epoch % 10 == 0 or epoch == self.max_iter:
                W = Z.T @ A
                scores = Z @ W
                slack = (D + scores - scores[rows, labels, None]).max(axis=1)
                norm2 = np.sum(W * W)
                primal = 0.5 * norm2 + caps @ slack
                dual = -0.5 * norm2 - np.sum(A * D)
                gap = primal - dual
                trace.append((epoch, primal, dual, gap))
                if abs(gap) <= self.tol * (1 + abs(primal)):
                    break
        else:
            raise RuntimeError(f"Joint solver stopped with gap {gap:.3g}.")
        self.X_ = X
        self.coef_ = W[:-1].T
        self.intercept_ = W[-1]
        self.dual_coef_ = A
        self.caps_ = caps
        self.cost_ = L.copy()
        self.primal_objective_ = primal
        self.dual_objective_ = dual
        self.primal_dual_gap_ = gap
        self.trace_ = np.asarray(trace)
        self.n_iter_ = epoch
        self.slack_ = slack
        self.constraint_residual_ = max(
            np.max(abs(A.sum(axis=1))), np.max(np.maximum(A - vertices, 0))
        )
        self.support_indices_ = np.flatnonzero(np.max(abs(A), axis=1) > 1e-8)
        return self

    def decision_function(self, X):
        X = prediction_matrix(X, self)
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[scores.argmax(axis=1)]


class WeightedSVM:
    """Binary SMO with individual box bounds and an unpenalized intercept."""

    def __init__(self, C=1.0, kernel="linear", sigma=1.0, degree=2,
                 tol=1e-8, max_iter=200000):
        self.C = C
        self.kernel = kernel
        self.sigma = sigma
        self.degree = degree
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y, class_weight=None, sample_weight=None):
        X, y, classes, labels = _data(X, y)
        self.classes_ = classes
        if len(self.classes_) != 2:
            raise ValueError("Exactly two classes are required.")
        check_kernel(self.kernel, self.sigma, self.degree)
        check_solver(self.tol, self.max_iter)
        s = 2.0 * labels - 1
        caps = _sample_caps(y, self.C, class_weight, sample_weight)
        lo, hi = np.minimum(s * caps, 0), np.maximum(s * caps, 0)
        K = kernel_matrix(X, X, self.kernel, self.sigma, self.degree)
        a = np.zeros(len(X))
        g = -s.copy()
        active = np.minimum(caps * 1e-8, 1e-12)
        for it in range(self.max_iter + 1):
            up = np.flatnonzero(a < hi - active)
            down = np.flatnonzero(a > lo + active)
            i = up[np.argmin(g[up])]
            gap = max(0.0, float(g[down].max() - g[i]))
            if gap <= self.tol:
                g = K @ a - s
                i = up[np.argmin(g[up])]
                gap = max(0.0, float(g[down].max() - g[i]))
                if gap <= self.tol:
                    break
            if it == self.max_iter:
                raise RuntimeError(f"Weighted SMO stopped with KKT gap {gap:.3g}.")
            diff = g[down] - g[i]
            q = np.maximum(K[i, i] + K[down, down] - 2 * K[i, down], 0)
            room = np.minimum(hi[i] - a[i], a[down] - lo[down])
            step = room.copy()
            pos = q > 0
            step[pos] = np.minimum(room[pos], np.maximum(diff[pos], 0) / q[pos])
            step[diff <= 0] = 0
            gain = diff * step - 0.5 * q * step ** 2
            j = np.argmax(gain)
            d = step[j]
            if d <= 0 or gain[j] <= 0:
                raise RuntimeError("No improving feasible pair")
            a[i] += d
            a[down[j]] -= d
            g += d * (K[:, i] - K[:, down[j]])
        free = (a > lo + active) & (a < hi - active)
        b = -g[free].mean() if free.any() else -0.5 * (g[down].max() + g[up].min())
        norm2 = a @ (K @ a)
        slack = np.maximum(1 - s * (K @ a + b), 0)
        self.primal_objective_ = 0.5 * norm2 + caps @ slack
        self.dual_objective_ = s @ a - 0.5 * norm2
        self.primal_dual_gap_ = self.primal_objective_ - self.dual_objective_
        self.X_ = X
        self.dual_coef_ = a
        self.intercept_ = float(b)
        self.alpha_ = s * a
        self.caps_ = caps
        # retain every nonzero coefficient so prediction does not truncate the model
        self.support_indices_ = np.flatnonzero(a != 0)
        self.kkt_violation_ = max(0.0, np.max(-(g[up] + b)), np.max(g[down] + b))
        self.constraint_residual_ = max(abs(a.sum()), np.max(np.maximum(lo - a, a - hi)), 0.0)
        self.n_iter_ = it
        return self

    def decision_function(self, X):
        X = prediction_matrix(X, self)
        sv = self.support_indices_
        K = kernel_matrix(X, self.X_[sv], self.kernel, self.sigma, self.degree)
        return K @ self.dual_coef_[sv] + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores >= 0).astype(int)]
