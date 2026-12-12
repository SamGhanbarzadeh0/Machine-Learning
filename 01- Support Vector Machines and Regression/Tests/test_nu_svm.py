import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_moons
from sklearn.svm import NuSVC as RefSVC, NuSVR as RefSVR, SVC, SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from nu_svm import NuSVC, NuSVR


@ pytest.mark.parametrize("nu", [0.23, 0.53, 0.83])
@ pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial"])
def test_classification_reference(nu, kernel):
    X, y = make_moons(60, noise=0.18, random_state=42)
    if kernel != "rbf":
        X[:, 0] += 3 * y
    m = NuSVC(nu=nu, kernel=kernel, sigma=0.7).fit(X, y)
    ref = RefSVC(nu=nu, kernel="poly" if kernel == "polynomial" else kernel,
                 degree=2, coef0=1, gamma=1 if kernel == "polynomial" else 1 / (2 * 0.7 ** 2),
                 tol=1e-9, shrinking=False).fit(X, y)
    assert m.rho_ > 0
    assert m.constraint_residual_ < 1e-10
    assert m.kkt_violation_ < 2e-8
    assert abs(m.primal_dual_gap_) < 1e-7
    np.testing.assert_allclose(m.decision_function(X) / m.rho_, ref.decision_function(X), atol=2e-3)
    assert np.mean(m.predict(X) == ref.predict(X)) == 1
    assert np.mean(m.slack_ > 1e-7) <= nu + 1e-8
    assert len(m.support_indices_) / len(y) >= nu - 1e-8
    assert np.max(np.diff(m.trace_[:, 1]), initial=0) <= 1e-10


@ pytest.mark.parametrize("nu", [0.23, 0.53, 0.83, 1.0])
@ pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial"])
def test_regression_reference(nu, kernel):
    X = np.linspace(-1, 1, 25)[:, None]
    y = np.sin(3 * X[:, 0]) + np.random.default_rng(42).normal(0, 0.1, len(X))
    m = NuSVR(nu=nu, C=1, kernel=kernel, sigma=0.5).fit(X, y)
    ref = RefSVR(nu=nu, C=1, kernel="poly" if kernel == "polynomial" else kernel,
                 degree=2, coef0=1, gamma=1 if kernel == "polynomial" else 2,
                 tol=1e-8, shrinking=False).fit(X, y)
    assert m.constraint_residual_ < 1e-9
    assert m.kkt_violation_ < 2e-6
    assert abs(m.primal_dual_gap_) < 2e-5
    np.testing.assert_allclose(m.predict(X), ref.predict(X), atol=5e-5)
    assert np.mean(m.slack_ > 2e-6) <= nu + 1e-8
    if m.epsilon_ > 2e-6:
        assert len(m.support_indices_) / len(y) >= nu - 1e-8
    assert np.max(np.diff(m.trace_[:, 1]), initial=0) <= 1e-10


def test_imbalanced_boundary():
    X = np.array([[-3], [-2], [-1], [1], [2]], dtype=float)
    y = [0, 0, 0, 1, 1]
    m = NuSVC(nu=0.8, kernel="linear").fit(X, y)
    assert m.nu_max_ == 0.8
    assert m.constraint_residual_ < 1e-12
    assert abs(m.primal_dual_gap_) < 1e-8
    with pytest.raises(ValueError):
        NuSVC(nu=0.81).fit(X, y)


def test_balanced_full_mass():
    X = [[-2], [-1], [1], [2]]
    m = NuSVC(nu=1, kernel="linear").fit(X, [0, 0, 1, 1])
    np.testing.assert_allclose(m.alpha_, 0.25)
    assert abs(m.primal_dual_gap_) < 1e-12


def test_zero_margin():
    m = NuSVC(nu=0.5).fit([[0], [0]], [0, 1])
    assert m.rho_ == 0
    assert abs(m.primal_dual_gap_) < 1e-12
    with pytest.raises(ValueError):
        _ = m.equivalent_C_


@ pytest.mark.parametrize("nu", [0.1, 0.5, 1.0])
def test_constant_target(nu):
    X = np.arange(5)[:, None]
    m = NuSVR(nu=nu).fit(X, np.full(5, 3.0))
    np.testing.assert_allclose(m.predict(X), 3.0, atol=1e-10)
    assert m.epsilon_ == 0
    assert abs(m.primal_dual_gap_) < 1e-10
    assert len(m.support_indices_) == 0


def test_duplicate_inputs():
    m = NuSVR(nu=0.5).fit([[0], [0], [0], [0]], [-1.0, 0.0, 1.0, 2.0])
    assert abs(m.primal_dual_gap_) < 1e-8
    assert m.kkt_violation_ < 1e-8


def test_equivalent_c_and_epsilon():
    X, y = make_moons(70, noise=0.2, random_state=42)
    m = NuSVC(0.5, sigma=0.7).fit(X, y)
    ref = SVC(C=m.equivalent_C_, gamma=1 / (2 * 0.7 ** 2), tol=1e-9).fit(X, y)
    np.testing.assert_allclose(m.decision_function(X) / m.rho_, ref.decision_function(X), atol=2e-5)
    X = np.linspace(-2, 2, 40)[:, None]
    y = np.sin(X[:, 0]) + np.random.default_rng(42).normal(0, 0.1, len(X))
    m = NuSVR(0.5, C=2, sigma=0.7).fit(X, y)
    ref = SVR(C=2, epsilon=m.epsilon_, gamma=1 / (2 * 0.7 ** 2), tol=1e-8).fit(X, y)
    np.testing.assert_allclose(m.predict(X), ref.predict(X), atol=2e-5)


def test_analytic_two_points():
    m = NuSVC(nu=0.5, kernel="linear").fit([[-1.0], [1.0]], [-1, 1])
    np.testing.assert_allclose(m.alpha_, [0.25, 0.25])
    assert m.rho_ == 0.5
    assert m.intercept_ == 0
    assert abs(m.primal_dual_gap_) < 1e-12
    np.testing.assert_allclose(m.decision_function([[-1.0], [1.0]]), [-0.5, 0.5])


def test_analytic_tube():
    m = NuSVR(nu=0.5, C=2, kernel="linear").fit([[0.0], [0.0]], [-1.0, 1.0])
    assert m.epsilon_ == 1
    assert m.intercept_ == 0
    assert abs(m.primal_dual_gap_) < 1e-12


def test_nonunique_margin_objective():
    X, y = make_moons(60, noise=0.18, random_state=42)
    X[:, 0] += 3 * y
    m = NuSVC(nu=0.2, kernel="linear").fit(X, y)
    ref = RefSVC(nu=0.2, kernel="linear", tol=1e-9, shrinking=False).fit(X, y)
    a = np.zeros(len(y))
    a[ref.support_] = ref.dual_coef_[0]
    a *= 0.2 / np.abs(a).sum()
    np.testing.assert_allclose(m.dual_objective_, -0.5 * np.linalg.norm(X.T @ a) ** 2, atol=1e-8)
    assert abs(m.primal_dual_gap_) < 1e-8
