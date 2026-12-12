import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.svm import OneClassSVM as RefSVM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from one_class_svm import OneClassSVM


@ pytest.mark.parametrize("nu", [0.13, 0.37, 0.71])
@ pytest.mark.parametrize("kernel", ["linear", "polynomial", "rbf"])
def test_reference(nu, kernel):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(45, 2)) + [3, 2]
    Z = rng.normal(size=(70, 2)) + [3, 2]
    m = OneClassSVM(nu, kernel, sigma=0.8).fit(X)
    ref = RefSVM(nu=nu, kernel="poly" if kernel == "polynomial" else kernel,
                 gamma=1 if kernel == "polynomial" else 1 / (2 * 0.8 ** 2),
                 degree=2, coef0=1, tol=1e-10, shrinking=False).fit(X)
    scale = nu * len(X)
    np.testing.assert_allclose(m.decision_function(Z), ref.decision_function(Z) / scale,
                               atol=3e-5, rtol=1e-5)
    assert np.array_equal(m.predict(Z), ref.predict(Z))
    assert m.constraint_residual_ < 1e-12
    assert m.kkt_violation_ < 1e-8
    assert abs(m.primal_dual_gap_) < 1e-7
    assert np.mean(m.slack_ > 1e-7) <= nu + 1e-8
    assert len(m.support_indices_) / len(X) >= nu - 1e-8
    assert np.max(np.diff(m.trace_[:, 1]), initial=0) < 1e-10


def test_two_points():
    m = OneClassSVM(0.8, kernel="linear").fit([[1], [2]])
    np.testing.assert_allclose(m.alpha_, [0.625, 0.375])
    assert m.rho_ == 2.75
    np.testing.assert_allclose(m.decision_function([[1], [2]]), [-1.375, 0])
    assert abs(m.primal_dual_gap_) < 1e-12


@ pytest.mark.parametrize("nu", [0.5, 1.0])
def test_full_or_saturated_mass(nu):
    m = OneClassSVM(nu, kernel="linear").fit([[1], [2]])
    assert m.constraint_residual_ < 1e-12
    assert abs(m.primal_dual_gap_) < 1e-12
    if nu == 0.5:
        np.testing.assert_allclose(m.alpha_, [1, 0])
        assert 1 <= m.rho_ <= 2
    else:
        np.testing.assert_allclose(m.alpha_, [0.5, 0.5])
        assert m.rho_ >= 3


@ pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial"])
def test_duplicate_inputs(kernel):
    m = OneClassSVM(0.3, kernel).fit(np.repeat([[2.0, 1.0]], 8, axis=0))
    np.testing.assert_allclose(m.decision_function([[2.0, 1.0]]), 0, atol=1e-12)
    assert abs(m.primal_dual_gap_) < 1e-12
    assert m.constraint_residual_ < 1e-12


def test_one_point():
    m = OneClassSVM(0.1).fit([[0.0]])
    assert m.rho_ == 1
    np.testing.assert_allclose(m.decision_function([[0.0], [1.0]]), [0, np.exp(-0.5) - 1])


@ pytest.mark.parametrize("nu", [0, -0.1, 1.1, np.nan])
def test_invalid_nu(nu):
    with pytest.raises(ValueError):
        OneClassSVM(nu).fit([[1], [2]])


def test_nonfinite_input():
    with pytest.raises(ValueError):
        OneClassSVM().fit([[np.nan]])


def test_iteration_limit():
    X = np.random.default_rng(42).normal(size=(40, 2))
    with pytest.raises(RuntimeError):
        OneClassSVM(max_iter=1).fit(X)
