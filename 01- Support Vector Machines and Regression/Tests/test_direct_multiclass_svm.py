import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize, LinearConstraint, Bounds
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from direct_multiclass_svm import CrammerSingerSVM, WeightedSVM, _simplex
from primal_svm import PrimalSVM


@pytest.mark.parametrize("mass", [0.2, 1.0, 3.0])
def test_simplex(mass):
    v = np.array([0.3, -2.0, 1.2, 0.6])
    p = _simplex(v, mass)
    assert np.min(p) >= 0
    np.testing.assert_allclose(p.sum(), mass, atol=1e-14)
    t = (v - p)[p > 0].mean()
    np.testing.assert_allclose(v[p > 0] - p[p > 0], t)
    assert np.all(v[p == 0] <= t + 1e-14)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_joint_epigraph(weighted, asymmetric):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 2))
    y = np.repeat(np.arange(3), 8)
    Z = np.column_stack((X, np.ones(len(X))))
    n = len(X)
    d = Z.shape[1]
    k = 3
    sw = rng.uniform(0.5, 1.5, n) if weighted else np.ones(n)
    cw = {2: 2.0} if weighted else {}
    L = 1 - np.eye(k)
    if asymmetric:
        L[2, 0] = 3
    m = CrammerSingerSVM(C=0.4).fit(X, y, class_weight=cw, sample_weight=sw, cost=L)
    caps = 0.4 * sw * np.array([cw.get(j, 1.0) for j in y])
    constraints, rhs = [], []
    for i in range(n):
        for j in range(k):
            if j == y[i]:
                continue
            a = np.zeros(d * k + n)
            a[y[i] * d:(y[i] + 1) * d] = Z[i]
            a[j * d:(j + 1) * d] = -Z[i]
            a[d * k + i] = 1
            constraints.append(a)
            rhs.append(L[y[i], j])

    def objective(t):
        return 0.5 * t[:d * k] @ t[:d * k] + caps @ t[d * k:]

    def grad(t):
        return np.r_[t[:d * k], caps]

    ref = minimize(objective, np.r_[np.zeros(d * k), L[y].max(axis=1)], jac=grad,
                   constraints=LinearConstraint(constraints, rhs, np.inf),
                   bounds=Bounds(np.r_[np.full(d * k, -np.inf), np.zeros(n)], np.inf),
                   method="SLSQP", options={"ftol": 1e-11, "maxiter": 500})
    assert ref.success
    np.testing.assert_allclose(m.primal_objective_, ref.fun, atol=2e-6)
    np.testing.assert_allclose(np.column_stack((m.coef_, m.intercept_)).ravel(), ref.x[:d * k], atol=2e-4)
    assert m.constraint_residual_ < 1e-12
    assert abs(m.primal_dual_gap_) < 1e-8 * (1 + m.primal_objective_)
    np.testing.assert_allclose(m.coef_.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(m.intercept_.sum(), 0, atol=1e-12)
    assert np.min(np.diff(m.trace_[:, 2]), initial=0) > -1e-10


def test_two_class_scaling():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(32, 2))
    y = np.where(X[:, 0] + rng.normal(0, 0.5, len(X)) > 0, 1, -1)
    m = CrammerSingerSVM(C=0.4).fit(X, y)
    ref = PrimalSVM(C=0.8, penalize_intercept=True).fit(X, y)
    scores = m.decision_function(X)
    np.testing.assert_allclose(scores[:, 1] - scores[:, 0], ref.decision_function(X), atol=2e-5)
    np.testing.assert_allclose(2 * m.primal_objective_, ref.primal_objective_, atol=1e-6)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial"])
@pytest.mark.parametrize("C", [0.3, 1.5])
def test_weighted_reference(kernel, C):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 2))
    y = np.where(X[:, 0] + rng.normal(0, 0.6, len(X)) > 0, 1, -1)
    Z = rng.normal(size=(30, 2))
    sw = rng.uniform(0.5, 1.5, len(X))
    cw = {1: 2.5, -1: 0.8}
    m = WeightedSVM(C=C, kernel=kernel, sigma=0.8).fit(X, y, cw, sw)
    ref = SVC(C=C, kernel="poly" if kernel == "polynomial" else kernel,
              gamma=1 if kernel == "polynomial" else 1 / (2 * 0.8 ** 2),
              coef0=1, degree=2, class_weight=cw, tol=1e-10, shrinking=False).fit(X, y, sample_weight=sw)
    np.testing.assert_allclose(m.decision_function(Z), ref.decision_function(Z), atol=2e-4, rtol=1e-5)
    assert np.array_equal(m.predict(Z), ref.predict(Z))
    assert m.constraint_residual_ < 1e-11
    assert m.kkt_violation_ < 2e-8
    assert abs(m.primal_dual_gap_) < 2e-6
    assert np.all(m.alpha_ >= -1e-12)
    assert np.all(m.alpha_ <= m.caps_ + 1e-12)


def test_weighted_two_points():
    m = WeightedSVM(C=0.3).fit([[-1.0], [1.0]], [-1, 1], sample_weight=[1.0, 2.0])
    np.testing.assert_allclose(m.alpha_, [0.3, 0.3])
    np.testing.assert_allclose(m.intercept_, 0.4)
    assert abs(m.primal_dual_gap_) < 1e-12


def test_weighted_coincident_points():
    m = WeightedSVM(C=1).fit([[0.0], [0.0]], [-1, 1], sample_weight=[1, 2])
    np.testing.assert_allclose(m.decision_function([[0.0]]), 1)
    assert abs(m.primal_dual_gap_) < 1e-12


def test_joint_zero_cost():
    m = CrammerSingerSVM().fit([[0.0], [1.0], [2.0]], [0, 1, 2], cost=np.zeros((3, 3)))
    np.testing.assert_allclose(m.coef_, 0)
    assert abs(m.primal_dual_gap_) < 1e-12


@pytest.mark.parametrize("model", [WeightedSVM, CrammerSingerSVM])
@pytest.mark.parametrize("sw", [[0, 1], [-1, 1], [np.nan, 1], [1]])
def test_invalid_weights(model, sw):
    with pytest.raises(ValueError):
        model().fit([[0], [1]], [0, 1], sample_weight=sw)


@pytest.mark.parametrize("L", [np.ones((2, 2)), [[0, -1], [1, 0]], [[0, 1], [1, np.nan]]])
def test_invalid_cost(L):
    with pytest.raises(ValueError):
        CrammerSingerSVM().fit([[0], [1]], [0, 1], cost=L)


def test_iteration_limit():
    with pytest.raises(RuntimeError):
        CrammerSingerSVM(max_iter=1).fit([[0], [1], [2]], [0, 1, 2])
