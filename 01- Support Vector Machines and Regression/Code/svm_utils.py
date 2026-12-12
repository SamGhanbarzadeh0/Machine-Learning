"""Box-constrained dual diagnostics and input checks."""

import numpy as np


def box_threshold(a, g, cap):
    active = min(1e-9, cap * 1e-7)
    free = (a > active) & (a < cap - active)
    if np.any(free):
        return float(g[free].mean())
    lower = g[a >= cap - active]
    upper = g[a <= active]
    lo = lower.max() if len(lower) else -np.inf
    hi = upper.min() if len(upper) else np.inf
    if np.isfinite(lo) and np.isfinite(hi):
        return float((lo + hi) / 2)
    return float(lo if np.isfinite(lo) else hi)


def box_kkt_residual(a, g, cap, t):
    active = min(1e-9, cap * 1e-7)
    low = np.where(a < cap - active, np.maximum(t - g, 0), 0)
    high = np.where(a > active, np.maximum(g - t, 0), 0)
    return float(max(low.max(), high.max()))


def check_solver(tol, max_iter):
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Tolerance must be positive and finite")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("Invalid iteration limit")


def prediction_matrix(X, model):
    if not hasattr(model, "X_"):
        raise RuntimeError("Fit the model before predicting")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != model.X_.shape[1]:
        raise ValueError("Test feature dimension differs from training")
    if not np.isfinite(X).all():
        raise ValueError("Features must be finite")
    return X


def check_labels(y):
    if y.dtype.kind in "fc" and not np.isfinite(y).all():
        raise ValueError("Labels must be finite")
