"""Fixed-mass dual solvers for nu-SVC and nu-SVR."""

import numpy as np

from kernels import kernel_matrix, check_kernel
from svm_utils import (box_threshold, box_kkt_residual, check_solver,
                       prediction_matrix, check_labels)


def _solve(K, index, sign, linear, cap, mass, tol, max_iter):
    """Minimize the quadratic over two capped simplices by pair updates."""
    groups = [np.flatnonzero(sign == s) for s in (1, -1)]
    a = np.zeros(len(sign))
    for group in groups:
        if mass > cap * len(group) + 1e-12:
            raise ValueError("Infeasible nu for the group sizes.")
        a[group] = min(cap, mass / len(group))
    beta = np.bincount(index, weights=sign * a, minlength=len(K))
    g = sign * (K @ beta)[index] + linear
    active = min(1e-12, cap * 1e-8)
    trace = []
    for it in range(max_iter + 1):
        for refresh in (False, True):
            gap = 0.0
            best_gain = 0.0
            best = None
            for group in groups:
                up = group[a[group] < cap - active]
                down = group[a[group] > active]
                if not len(up) or not len(down):
                    continue
                i = up[np.argmin(g[up])]
                diff = g[down] - g[i]
                gap = max(gap, float(diff.max()))
                if diff.max() <= tol:
                    continue
                ii, jj = index[i], index[down]
                curvature = np.maximum(K[ii, ii] + K[jj, jj] - 2 * K[ii, jj], 0)
                room = np.minimum(cap - a[i], a[down])
                # zero curvature gives a linear objective along the pair
                step = room.copy()
                interior = (curvature > 0) & (diff > 0) & (diff < curvature * room)
                step[interior] = diff[interior] / curvature[interior]
                step[diff <= 0] = 0
                gain = diff * step - 0.5 * curvature * step ** 2
                k = np.argmax(gain)
                if gain[k] > best_gain:
                    best_gain = gain[k]
                    best = i, down[k], step[k]
            if gap > tol or refresh:
                break
            # recompute the gradient before accepting the KKT gap
            beta = np.bincount(index, weights=sign * a, minlength=len(K))
            g = sign * (K @ beta)[index] + linear
        if it % 100 == 0 or gap <= tol:
            trace.append((it, float(0.5 * a @ (g + linear)), gap))
        if gap <= tol:
            break
        if it == max_iter or best is None:
            raise RuntimeError(f"Pair solver stopped with KKT gap {gap:.3g}.")
        i, j, step = best
        a[i] += step
        a[j] -= step
        g += step * sign * sign[i] * (K[index, index[i]] - K[index, index[j]])
    beta = np.bincount(index, weights=sign * a, minlength=len(K))
    g = sign * (K @ beta)[index] + linear
    return a, g, np.asarray(trace), it


class NuSVC:
    """Binary nu-SVC in the normalized dual convention."""

    def __init__(self, nu=0.5, kernel="rbf", degree=2, sigma=1.0,
                 tol=1e-9, max_iter=200000):
        self.nu = nu
        self.kernel = kernel
        self.degree = degree
        self.sigma = sigma
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        _check(X, y, self)
        check_labels(y)
        classes, counts = np.unique(y, return_counts=True)
        self.classes_ = classes
        if len(counts) != 2:
            raise ValueError("Exactly two classes are required.")
        n = len(y)
        self.nu_max_ = 2 * counts.min() / n
        if self.nu > self.nu_max_ + 1e-12:
            raise ValueError("nu exceeds 2 * min(n_positive, n_negative) / n.")
        s = np.where(y == self.classes_[1], 1.0, -1.0)
        K = kernel_matrix(X, X, self.kernel, self.sigma, self.degree)
        cap = 1 / n
        a, g, trace, iterations = _solve(
            K, np.arange(n), s, np.zeros(n), cap, self.nu / 2,
            self.tol, self.max_iter)
        self.trace_ = trace
        self.n_iter_ = iterations
        tp = box_threshold(a[s == 1], g[s == 1], cap)
        tm = box_threshold(a[s == -1], g[s == -1], cap)
        self.rho_ = max(0.0, (tp + tm) / 2)
        self.intercept_ = (tm - tp) / 2
        self.alpha_ = a
        self.dual_coef_ = a * s
        self.X_ = X
        self.support_indices_ = np.flatnonzero(a > 1e-8 * cap)
        scores = K @ self.dual_coef_ + self.intercept_
        self.slack_ = np.maximum(self.rho_ - s * scores, 0)
        norm2 = self.dual_coef_ @ K @ self.dual_coef_
        self.primal_objective_ = 0.5 * norm2 - self.nu * self.rho_ + self.slack_.mean()
        self.dual_objective_ = -0.5 * norm2
        self.primal_dual_gap_ = self.primal_objective_ - self.dual_objective_
        self.kkt_violation_ = max(box_kkt_residual(a[s == 1], g[s == 1], cap, tp),
                                  box_kkt_residual(a[s == -1], g[s == -1], cap, tm))
        self.constraint_residual_ = max(abs(a.sum() - self.nu), abs(a @ s),
                                        max(0.0, -a.min(), a.max() - cap))
        self.converged_ = True
        return self

    @property
    def equivalent_C_(self):
        if self.rho_ <= 1e-12:
            raise ValueError("No positive-margin C-SVC rescaling.")
        return 1 / (len(self.X_) * self.rho_)

    def decision_function(self, X):
        X = prediction_matrix(X, self)
        indices = np.flatnonzero(self.dual_coef_)
        K = kernel_matrix(X, self.X_[indices], self.kernel, self.sigma, self.degree)
        return K @ self.dual_coef_[indices] + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores >= 0).astype(int)]


class NuSVR:
    """Nu-SVR with per-sample cap C, matching LIBSVM scaling."""

    def __init__(self, nu=0.5, C=1.0, kernel="rbf", degree=2, sigma=1.0,
                 tol=1e-7, max_iter=200000):
        self.nu = nu
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.sigma = sigma
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        _check(X, y, self)
        if not np.isfinite(y).all() or not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("Finite targets and positive C are required.")
        n = len(y)
        K = kernel_matrix(X, X, self.kernel, self.sigma, self.degree)
        a, g, trace, iterations = _solve(
            K, np.tile(np.arange(n), 2), np.repeat([1.0, -1.0], n),
            np.r_[-y, y], self.C, self.C * self.nu * n / 2,
            self.tol, self.max_iter)
        self.alpha_ = a[:n]
        self.alpha_star_ = a[n:]
        self.trace_ = trace
        self.n_iter_ = iterations
        tp = box_threshold(a[:n], g[:n], self.C)
        tm = box_threshold(a[n:], g[n:], self.C)
        self.epsilon_ = max(0.0, -(tp + tm) / 2)
        self.intercept_ = (tm - tp) / 2
        self.dual_coef_ = self.alpha_ - self.alpha_star_
        self.X_ = X
        self.support_indices_ = np.flatnonzero(abs(self.dual_coef_) > 1e-8 * self.C)
        residual = y - K @ self.dual_coef_ - self.intercept_
        self.slack_ = np.maximum(abs(residual) - self.epsilon_, 0)
        norm2 = self.dual_coef_ @ K @ self.dual_coef_
        self.primal_objective_ = 0.5 * norm2 + self.C * (n * self.nu * self.epsilon_ + self.slack_.sum())
        self.dual_objective_ = -0.5 * norm2 + y @ self.dual_coef_
        self.primal_dual_gap_ = self.primal_objective_ - self.dual_objective_
        self.kkt_violation_ = max(box_kkt_residual(a[:n], g[:n], self.C, -self.intercept_ - self.epsilon_),
                                  box_kkt_residual(a[n:], g[n:], self.C, self.intercept_ - self.epsilon_))
        self.constraint_residual_ = max(abs(a.sum() - self.C * n * self.nu),
                                        abs(self.dual_coef_.sum()),
                                        max(0.0, -a.min(), a.max() - self.C))
        self.converged_ = True
        return self

    def predict(self, X):
        X = prediction_matrix(X, self)
        indices = np.flatnonzero(self.dual_coef_)
        K = kernel_matrix(X, self.X_[indices], self.kernel, self.sigma, self.degree)
        return K @ self.dual_coef_[indices] + self.intercept_


def _check(X, y, model):
    if X.ndim != 2 or not X.size or y.ndim != 1 or len(X) != len(y):
        raise ValueError("Expected a nonempty feature matrix and target vector.")
    if not np.isfinite(X).all():
        raise ValueError("Features must be finite.")
    if not 0 < model.nu <= 1:
        raise ValueError("Nu must lie in (0, 1]")
    check_solver(model.tol, model.max_iter)
    check_kernel(model.kernel, model.sigma, model.degree)
