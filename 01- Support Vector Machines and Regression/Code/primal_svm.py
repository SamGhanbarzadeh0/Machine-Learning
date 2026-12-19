"""Linear margin losses and least-squares support vector models."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from kernels import kernel_matrix, check_kernel
from svm_utils import check_solver, prediction_matrix, check_labels


def margin_loss(r, loss, epsilon=0.0):
    if loss in ("hinge", "squared_hinge"):
        v = np.maximum(r, 0)
    else:
        v = np.maximum(abs(r) - epsilon, 0)
    return v ** 2 if loss.startswith("squared") else v


def _prox(v, loss, epsilon, c):
    if loss == "hinge":
        return v - np.clip(v, 0, c)
    if loss == "squared_hinge":
        return np.where(v > 0, v / (1 + 2 * c), v)
    if loss == "epsilon":
        return np.sign(v) * (abs(v) - np.clip(abs(v) - epsilon, 0, c))
    return np.sign(v) * (abs(v) - 2 * c / (1 + 2 * c) * np.maximum(abs(v) - epsilon, 0))


def _dual(lam, A, d, loss, C, epsilon, penalize_intercept):
    classification = loss in ("hinge", "squared_hinge")
    squared = loss.startswith("squared")
    a = np.maximum(lam, 0) if classification else lam.copy()
    if not squared:
        a = np.clip(a, 0 if classification else -C, C)
    if not penalize_intercept:
        # balance the signed mass without leaving the dual box
        signed = a * A[:, -1]
        pos, neg = signed > 0, signed < 0
        p, n = signed[pos].sum(), -signed[neg].sum()
        if p > n:
            a[pos] *= n / p
        elif n > p:
            a[neg] *= p / n
    w = (A if penalize_intercept else A[:, :-1]).T @ a
    value = d @ a - 0.5 * (w @ w)
    if not classification:
        value -= epsilon * abs(a).sum()
    if squared:
        value -= (a @ a) / (4 * C)
    return a, float(value)


class PrimalSVM:
    """ADMM for four linear margin losses with optional bias penalty."""

    def __init__(self, C=1.0, loss="hinge", epsilon=0.1, eta=1.0,
                 tol=1e-8, max_iter=50000, penalize_intercept=False):
        self.C = C
        self.loss = loss
        self.epsilon = epsilon
        self.eta = eta
        self.tol = tol
        self.max_iter = max_iter
        self.penalize_intercept = penalize_intercept

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or not X.size or y.shape != (len(X),):
            raise ValueError("Expected a feature matrix and target vector.")
        if not np.isfinite(X).all():
            raise ValueError("Features must be finite")
        if self.loss not in ("hinge", "squared_hinge", "epsilon", "squared_epsilon"):
            raise ValueError("Unknown loss.")
        if not np.isfinite([self.C, self.epsilon, self.eta]).all():
            raise ValueError("Optimization parameters must be finite")
        if min(self.C, self.eta) <= 0 or self.epsilon < 0:
            raise ValueError("Invalid optimization parameters")
        check_solver(self.tol, self.max_iter)
        classification = self.loss in ("hinge", "squared_hinge")
        if classification:
            check_labels(y)
            classes = np.unique(y)
            if len(classes) != 2:
                raise ValueError("Exactly two classes are required")
            self.classes_ = classes
            y = np.where(y == classes[1], 1.0, -1.0)
        else:
            y = np.asarray(y, dtype=float)
            if not np.isfinite(y).all():
                raise ValueError("Targets must be finite")
        A = np.column_stack((X, np.ones(len(X))))
        d = np.ones(len(X)) if classification else y
        if classification:
            A = y[:, None] * A
        R = np.ones(A.shape[1])
        R[-1] = float(self.penalize_intercept)
        C, eta = self.C, self.eta
        # the coefficient matrix is constant throughout ADMM
        factor = cho_factor(np.diag(R) + eta * (A.T @ A))
        z, u = d.copy(), np.zeros(len(d))
        trace = []
        for it in range(1, self.max_iter + 1):
            theta = cho_solve(factor, eta * (A.T @ (d - z + u)))
            r = d - A @ theta
            old = z
            z = _prox(r + u, self.loss, self.epsilon, C / eta)
            u += r - z
            if it == 1 or it % 10 == 0 or it == self.max_iter:
                a, dual = _dual(eta * u, A, d, self.loss, C, self.epsilon, self.penalize_intercept)
                primal = float(0.5 * (R * theta) @ theta + C * margin_loss(r, self.loss, self.epsilon).sum())
                gap = primal - dual
                rp = np.linalg.norm(r - z, ord=np.inf)
                rd = np.linalg.norm(eta * A.T @ (z - old), ord=np.inf)
                trace.append((it, primal, gap, rp, rd))
                if abs(gap) <= self.tol * (1 + abs(primal)) and max(rp, rd) <= 100 * self.tol:
                    break
        else:
            raise RuntimeError("Primal solver reached the iteration limit.")
        self.X_ = X
        self.coef_ = theta[:-1]
        self.intercept_ = float(theta[-1])
        self.dual_coef_ = a
        self.trace_ = np.asarray(trace)
        self.n_iter_ = it
        self.primal_objective_ = primal
        self.dual_objective_ = dual
        self.primal_dual_gap_ = gap
        self.primal_residual_ = rp
        self.dual_residual_ = rd
        self.active_fraction_ = np.mean(abs(a) > 1e-6 * max(1, C))
        return self

    def decision_function(self, X):
        X = prediction_matrix(X, self)
        return X @ self.coef_ + self.intercept_

    def predict(self, X):
        f = self.decision_function(X)
        if self.loss in ("hinge", "squared_hinge"):
            return self.classes_[(f >= 0).astype(int)]
        return f


class LeastSquaresSVM:
    """Squared residuals with a free intercept and linear or kernel features."""

    def __init__(self, C=1.0, kernel="linear", sigma=1.0, degree=2):
        self.C = C
        self.kernel = kernel
        self.sigma = sigma
        self.degree = degree

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or not X.size or y.shape != (len(X),):
            raise ValueError("Expected a feature matrix and target vector.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Inputs must be finite.")
        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C must be positive and finite.")
        check_kernel(self.kernel, self.sigma, self.degree)
        lam = 1 / self.C
        self.X_ = X
        if self.kernel == "linear":
            Xc, yc = X - X.mean(axis=0), y - y.mean()
            H = Xc.T @ Xc + lam * np.eye(X.shape[1])
            self.coef_ = cho_solve(cho_factor(H), Xc.T @ yc)
            self.intercept_ = float(y.mean() - X.mean(axis=0) @ self.coef_)
            self.dual_coef_ = self.C * (y - self.predict(X))
            norm2 = self.coef_ @ self.coef_
        else:
            K = kernel_matrix(X, X, self.kernel, self.sigma, self.degree)
            H = K + lam * np.eye(len(X))
            # eliminate the free intercept using the zero-sum dual constraint
            v, u = cho_solve(cho_factor(H), np.column_stack((y, np.ones(len(X))))).T
            self.intercept_ = float(v.sum() / u.sum())
            self.dual_coef_ = v - u * self.intercept_
            norm2 = self.dual_coef_ @ K @ self.dual_coef_
        r = y - self.predict(X)
        self.condition_ = np.linalg.cond(H)
        self.primal_objective_ = float(0.5 * norm2 + 0.5 * self.C * (r @ r))
        if self.kernel == "linear":
            stationarity = X.T @ self.dual_coef_ - self.coef_
        else:
            stationarity = H @ self.dual_coef_ + self.intercept_ - y
        self.dual_residual_ = max(abs(self.dual_coef_.sum()), np.max(abs(stationarity)))
        self.active_fraction_ = np.mean(abs(self.dual_coef_) > 1e-6 * max(1, self.C))
        return self

    def predict(self, X):
        X = prediction_matrix(X, self)
        if self.kernel == "linear":
            return X @ self.coef_ + self.intercept_
        return kernel_matrix(X, self.X_, self.kernel, self.sigma, self.degree) @ self.dual_coef_ + self.intercept_
