"""Low-rank feature maps for Gaussian kernels."""

from numbers import Integral, Real

import numpy as np

from kernels import check_kernel, kernel_matrix


def _matrix(X, n_features=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError("Expected a finite feature matrix.")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError("Feature dimensions differ.")
    return X


def _check_components(n_components):
    if isinstance(n_components, (bool, np.bool_)):
        raise ValueError("Expected a positive integer for n_components.")
    if not isinstance(n_components, Integral) or n_components < 1:
        raise ValueError("Expected a positive integer for n_components.")


class NystromFeatures:
    """Gaussian kernel features from a subset of training observations."""

    def __init__(self, n_components=100, sigma=1.0, random_state=None,
                 rtol=1e-12):
        self.n_components = n_components
        self.sigma = sigma
        self.random_state = random_state
        self.rtol = rtol

    def fit(self, X):
        X = _matrix(X)
        _check_components(self.n_components)
        check_kernel("rbf", self.sigma, None)
        if len(X) == 0:
            raise ValueError("Expected at least one observation.")
        if self.n_components > len(X):
            raise ValueError("The landmark count must not exceed the sample count.")
        if not isinstance(self.rtol, Real):
            raise ValueError("rtol must lie between zero and one.")
        if not np.isfinite(self.rtol) or not 0 < self.rtol < 1:
            raise ValueError("rtol must lie between zero and one.")
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(len(X), self.n_components, replace=False)
        landmarks = X[indices]
        W = kernel_matrix(landmarks, landmarks, "rbf", self.sigma, None)
        eigvals, U = np.linalg.eigh((W + W.T) / 2)
        keep = eigvals > self.rtol * eigvals[-1]
        self.indices_ = indices
        self.landmarks_ = landmarks
        self.eigenvalues_ = eigvals[keep]
        self.normalization_ = U[:, keep] / np.sqrt(self.eigenvalues_)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if not hasattr(self, "normalization_"):
            raise RuntimeError("Fit the feature map before transforming.")
        X = _matrix(X, self.n_features_in_)
        K = kernel_matrix(X, self.landmarks_, "rbf", self.sigma, None)
        return K @ self.normalization_


class RandomFourierFeatures:
    """Random cosine features for the Gaussian kernel."""

    def __init__(self, n_components=100, sigma=1.0, random_state=None):
        self.n_components = n_components
        self.sigma = sigma
        self.random_state = random_state

    def fit(self, X):
        X = _matrix(X)
        _check_components(self.n_components)
        check_kernel("rbf", self.sigma, None)
        if len(X) == 0:
            raise ValueError("Expected at least one observation.")
        rng = np.random.default_rng(self.random_state)
        self.weights_ = rng.normal(0.0, 1 / self.sigma,
                                   size=(X.shape[1], self.n_components))
        self.offset_ = rng.uniform(0.0, 2 * np.pi, self.n_components)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if not hasattr(self, "weights_"):
            raise RuntimeError("Fit the feature map before transforming.")
        X = _matrix(X, self.n_features_in_)
        Z = X @ self.weights_ + self.offset_
        np.cos(Z, out=Z)
        Z *= np.sqrt(2 / self.n_components)
        return Z
