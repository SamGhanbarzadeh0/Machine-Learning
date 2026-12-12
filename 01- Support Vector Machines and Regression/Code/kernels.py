"""Linear, polynomial and Gaussian kernels, with symmetric Gram matrix construction."""

from math import exp, isfinite
from numbers import Integral


def dot(x, y):
    if len(x) != len(y):
        raise ValueError("Feature vectors must have the same dimension.")
    return sum(a * b for a, b in zip(x, y))


def kernel_value(x, y, kind="linear", *, degree=2, sigma=1.0):
    if len(x) != len(y):
        raise ValueError("Feature dimensions differ.")
    if kind == "linear":
        return dot(x, y)
    if kind == "polynomial":
        if not isinstance(degree, Integral) or degree < 1:
            raise ValueError("Polynomial degree must be a positive integer.")
        return (dot(x, y) + 1.0) ** degree
    if kind == "rbf":
        if sigma is None or not isfinite(sigma) or sigma <= 0:
            raise ValueError("RBF sigma must be positive.")
        return exp(-sum((a - b) ** 2 for a, b in zip(x, y)) / (2.0 * sigma * sigma))
    raise ValueError("Kernel must be 'linear', 'polynomial', or 'rbf'.")


def gram_matrix(X, kind="linear", *, degree=2, sigma=1.0):
    n = len(X)
    K = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            value = kernel_value(X[i], X[j], kind, degree=degree, sigma=sigma)
            K[i][j] = K[j][i] = value
    return K


def kernel_matrix(X, Z, kernel, sigma, degree):
    import numpy as np

    G = X @ Z.T
    if kernel == "linear":
        return G
    if kernel == "polynomial":
        return (1 + G) ** degree
    if kernel != "rbf":
        raise ValueError("Unknown kernel")
    # roundoff can make squared distances slightly negative
    d2 = np.sum(X * X, axis=1)[:, None] + np.sum(Z * Z, axis=1) - 2 * G
    return np.exp(-np.maximum(d2, 0) / (2 * sigma ** 2))


def check_kernel(kernel, sigma, degree):
    if kernel not in ("linear", "rbf", "polynomial"):
        raise ValueError("Unknown kernel")
    if kernel == "rbf" and (sigma is None or not isfinite(sigma) or sigma <= 0):
        raise ValueError("Sigma must be positive and finite")
    if kernel == "polynomial" and (not isinstance(degree, Integral) or degree < 1):
        raise ValueError("Degree must be a positive integer")
