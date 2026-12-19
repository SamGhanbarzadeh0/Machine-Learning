"""One-class support estimation with a capped-simplex dual."""

import numpy as np

from kernels import kernel_matrix, check_kernel
from svm_utils import (box_threshold, box_kkt_residual, check_solver,
                       prediction_matrix)


class OneClassSVM:
    """Pairwise coordinate minimization in the normalized dual."""

    def __init__(self, nu=0.1, kernel="rbf", sigma=1.0, degree=2,
                 tol=1e-9, max_iter=200000):
        self.nu = nu
        self.kernel = kernel
        self.sigma = sigma
        self.degree = degree
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.size or not np.isfinite(X).all():
            raise ValueError("Expected a finite, nonempty feature matrix.")
        if not 0 < self.nu <= 1:
            raise ValueError("Nu must lie in (0, 1]")
        check_solver(self.tol, self.max_iter)
        check_kernel(self.kernel, self.sigma, self.degree)
        n = len(X)
        K = kernel_matrix(X, X, self.kernel, self.sigma, self.degree)
        cap = 1 / (self.nu * n)
        # uniform mass is feasible for every nu in (0, 1]
        a = np.full(n, 1 / n)
        g = K @ a
        active = min(1e-12, cap * 1e-8)
        trace = []
        for it in range(self.max_iter + 1):
            up = np.flatnonzero(a < cap - active)
            down = np.flatnonzero(a > active)
            gap = max(0.0, float(g[down].max() - g[up].min())) if len(up) and len(down) else 0.0
            if gap <= self.tol:
                # refresh the gradient before accepting convergence
                g = K @ a
                gap = max(0.0, float(g[down].max() - g[up].min())) if len(up) and len(down) else 0.0
            if it % 100 == 0 or gap <= self.tol:
                trace.append((it, float(0.5 * a @ g), gap))
            if gap <= self.tol:
                break
            if it == self.max_iter:
                raise RuntimeError(f"Pair solver stopped with KKT gap {gap:.3g}.")
            i = up[np.argmin(g[up])]
            diff = g[down] - g[i]
            curvature = np.maximum(K[i, i] + K[down, down] - 2 * K[i, down], 0)
            room = np.minimum(cap - a[i], a[down])
            step = room.copy()
            positive = curvature > 0
            step[positive] = np.minimum(room[positive], np.maximum(diff[positive], 0) / curvature[positive])
            step[diff <= 0] = 0
            gain = diff * step - 0.5 * curvature * step ** 2
            k = np.argmax(gain)
            if gain[k] <= 0:
                raise RuntimeError("No improving feasible pair.")
            j, d = down[k], step[k]
            a[i] += d
            a[j] -= d
            g += d * (K[:, i] - K[:, j])
        self.X_ = X
        self.alpha_ = a
        self.cap_ = cap
        self.rho_ = box_threshold(a, g, cap)
        self.support_indices_ = np.flatnonzero(a > active)
        self.dual_coef_ = a[self.support_indices_]
        self.trace_ = np.asarray(trace)
        self.n_iter_ = it
        self.slack_ = np.maximum(self.rho_ - g, 0)
        self.primal_objective_ = 0.5 * a @ g + cap * self.slack_.sum() - self.rho_
        self.dual_objective_ = -0.5 * a @ g
        self.primal_dual_gap_ = self.primal_objective_ - self.dual_objective_
        self.kkt_violation_ = box_kkt_residual(a, g, cap, self.rho_)
        self.constraint_residual_ = max(abs(a.sum() - 1), max(0.0, -a.min(), a.max() - cap))
        return self

    def decision_function(self, X):
        X = prediction_matrix(X, self)
        K = kernel_matrix(X, self.X_[self.support_indices_], self.kernel, self.sigma, self.degree)
        return K @ self.dual_coef_ - self.rho_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)
