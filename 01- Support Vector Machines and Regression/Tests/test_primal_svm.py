import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from primal_svm import PrimalSVM, LeastSquaresSVM, margin_loss, _prox


@ pytest.mark.parametrize("loss,v,expected", [
    ("hinge", [-2, 0.5, 3], [-2, 0, 2]),
    ("squared_hinge", [-2, 0.5, 3], [-2, 1 / 6, 1]),
    ("epsilon", [-3, -0.6, 0.2, 3], [-2, -0.5, 0.2, 2]),
    ("squared_epsilon", [-2, 0.2, 2], [-1, 0.2, 1]),
])
def test_prox(loss, v, expected):
    np.testing.assert_allclose(_prox(np.asarray(v), loss, 0.5, 1), expected)


@ pytest.mark.parametrize("C", [0.3, 1.0, 3.0])
@ pytest.mark.parametrize("loss", ["hinge", "epsilon"])
def test_linear_dual_reference(C, loss):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(45, 3))
    y = X @ [1, -0.7, 0.5] + 0.4 + rng.normal(0, 0.4, len(X))
    if loss == "hinge":
        y = np.where(y >= 0, 1, -1)
        ref = SVC(C=C, kernel="linear", tol=1e-10, shrinking=False).fit(X, y)
        r = 1 - y * ref.decision_function(X)
    else:
        ref = SVR(C=C, kernel="linear", epsilon=0.2, tol=1e-10, shrinking=False).fit(X, y)
        r = y - ref.predict(X)
    m = PrimalSVM(C=C, loss=loss, epsilon=0.2).fit(X, y)
    obj = 0.5 * np.sum(ref.coef_ ** 2) + C * margin_loss(r, loss, 0.2).sum()
    np.testing.assert_allclose(m.primal_objective_, obj, atol=2e-6, rtol=1e-7)
    assert abs(m.primal_dual_gap_) <= 1e-8 * (1 + m.primal_objective_)
    np.testing.assert_allclose(m.coef_, ref.coef_.ravel(), atol=2e-4)
    a = m.dual_coef_ * y if loss == "hinge" else m.dual_coef_
    assert abs(a.sum()) < 1e-12
    assert np.max(abs(m.dual_coef_)) <= C + 1e-12


@ pytest.mark.parametrize("loss", ["squared_hinge", "squared_epsilon"])
@ pytest.mark.parametrize("penalize", [False, True])
def test_squared_reference(loss, penalize):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 2)) + [1, -1]
    y = X @ [1, 2] + 0.5 + rng.normal(0, 0.5, len(X))
    C, eps = 0.7, 0.15
    A = np.column_stack((X, np.ones(len(X))))
    if loss == "squared_hinge":
        y = np.where(y >= 0, 1, -1)
        def residual(t):
            return np.r_[t if penalize else t[:-1], np.sqrt(2 * C) * np.maximum(1 - y * (A @ t), 0)]
        if penalize:
            lib = LinearSVC(C=C, loss="squared_hinge", dual=False, fit_intercept=False, tol=1e-10).fit(A, y)
    else:
        def residual(t):
            return np.r_[t if penalize else t[:-1], np.sqrt(2 * C) * np.maximum(abs(y - A @ t) - eps, 0)]
        if penalize:
            lib = LinearSVR(C=C, loss="squared_epsilon_insensitive", epsilon=eps, dual=False, fit_intercept=False, tol=1e-10).fit(A, y)
    ref = least_squares(residual, np.zeros(3), ftol=1e-12, xtol=1e-12, gtol=1e-12)
    m = PrimalSVM(C=C, epsilon=eps, loss=loss, penalize_intercept=penalize).fit(X, y)
    np.testing.assert_allclose(m.primal_objective_, ref.cost, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(np.r_[m.coef_, m.intercept_], ref.x, atol=2e-5)
    if penalize:
        np.testing.assert_allclose(np.r_[m.coef_, m.intercept_], lib.coef_.ravel(), atol=2e-5)


@ pytest.mark.parametrize("loss,w", [("hinge", 1.0), ("squared_hinge", 0.8), ("epsilon", 1.0), ("squared_epsilon", 0.8)])
def test_two_points(loss, w):
    m = PrimalSVM(loss=loss, epsilon=0.0).fit([[-1], [1]], [-1, 1])
    np.testing.assert_allclose(m.coef_, [w], atol=2e-5)
    assert abs(m.intercept_) < 1e-8


@ pytest.mark.parametrize("loss", ["epsilon", "squared_epsilon"])
def test_constant_target(loss):
    m = PrimalSVM(loss=loss, epsilon=0.0).fit(np.ones((6, 2)), np.full(6, 3.0))
    np.testing.assert_allclose(m.predict([[1, 1]]), [3], atol=2e-5)
    assert np.linalg.norm(m.coef_) < 1e-5


@ pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
def test_ls_linear_ridge(C):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(25, 4))
    X[:, -1] = X[:, 0]
    y = rng.normal(size=len(X))
    m = LeastSquaresSVM(C=C).fit(X, y)
    ref = Ridge(alpha=1 / C).fit(X, y)
    np.testing.assert_allclose(m.coef_, ref.coef_, atol=1e-10)
    np.testing.assert_allclose(m.predict(X), ref.predict(X), atol=1e-10)
    assert m.dual_residual_ < 1e-9


@ pytest.mark.parametrize("kernel", ["rbf", "polynomial"])
@ pytest.mark.parametrize("C", [0.1, 2.0])
def test_ls_kernel_ridge(C, kernel):
    rng = np.random.default_rng(42)
    X, Z = rng.normal(size=(20, 2)), rng.normal(size=(15, 2))
    y = rng.normal(size=len(X))
    if kernel == "rbf":
        K = np.exp(-((X[:, None] - X[None]) ** 2).sum(axis=2) / 2)
        G = np.exp(-((Z[:, None] - X[None]) ** 2).sum(axis=2) / 2)
    else:
        K, G = (1 + X @ X.T) ** 2, (1 + Z @ X.T) ** 2
    Kc = K - K.mean(axis=0) - K.mean(axis=1)[:, None] + K.mean()
    Gc = G - K.mean(axis=0) - G.mean(axis=1)[:, None] + K.mean()
    ref = KernelRidge(alpha=1 / C, kernel="precomputed").fit(Kc, y - y.mean())
    m = LeastSquaresSVM(C=C, kernel=kernel).fit(X, y)
    np.testing.assert_allclose(m.predict(Z), ref.predict(Gc) + y.mean(), atol=1e-10)
    assert m.dual_residual_ < 1e-9


def test_ls_constant():
    m = LeastSquaresSVM(kernel="rbf").fit([[0], [0], [1]], [3, 3, 3])
    np.testing.assert_allclose(m.predict([[0], [1], [2]]), 3, atol=1e-12)


def test_iteration_limit():
    with pytest.raises(RuntimeError):
        PrimalSVM(max_iter=1).fit([[-1], [1]], [-1, 1])


@ pytest.mark.parametrize("C", [0, -1, np.nan])
def test_invalid_penalty(C):
    with pytest.raises(ValueError):
        PrimalSVM(C=C).fit([[-1], [1]], [-1, 1])
    with pytest.raises(ValueError):
        LeastSquaresSVM(C=C).fit([[-1], [1]], [-1, 1])
