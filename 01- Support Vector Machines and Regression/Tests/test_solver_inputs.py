import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from kernels import kernel_matrix, kernel_value
from nu_svm import NuSVC, NuSVR
from one_class_svm import OneClassSVM
from primal_svm import PrimalSVM, LeastSquaresSVM
from direct_multiclass_svm import CrammerSingerSVM, WeightedSVM
from svm import BinarySVM
from svr import EpsilonSVR


@pytest.mark.parametrize("model", [NuSVC, NuSVR])
@pytest.mark.parametrize("kwargs", [{"sigma": np.nan}, {"sigma": np.inf},
                                    {"tol": np.nan}, {"tol": np.inf},
                                    {"max_iter": 1.5}])
def test_invalid_nu_settings(model, kwargs):
    with pytest.raises(ValueError):
        model(**kwargs).fit([[-1], [1]], [-1, 1])


@pytest.mark.parametrize("model", [NuSVC, NuSVR, OneClassSVM, WeightedSVM,
                                    LeastSquaresSVM])
def test_numpy_degree(model):
    m = model(kernel="polynomial", degree=np.int64(2))
    X = [[-1], [1]]
    if model is OneClassSVM:
        m.fit(X)
    else:
        m.fit(X, [-1, 1])
    assert np.isfinite(m.predict(X)).all()


@pytest.mark.parametrize("loss", ["hinge", "squared_hinge"])
@pytest.mark.parametrize("labels", [[0, 1], ["left", "right"]])
def test_primal_label_mapping(loss, labels):
    X = [[-2], [-1], [1], [2]]
    y = [labels[0]] * 2 + [labels[1]] * 2
    m = PrimalSVM(loss=loss).fit(X, y)
    ref = PrimalSVM(loss=loss).fit(X, [-1, -1, 1, 1])
    np.testing.assert_array_equal(m.predict(X), y)
    np.testing.assert_allclose(m.decision_function(X), ref.decision_function(X))


@pytest.mark.parametrize("model", [NuSVC, NuSVR, OneClassSVM, PrimalSVM,
                                    LeastSquaresSVM, CrammerSingerSVM, WeightedSVM])
def test_prediction_shape(model):
    m = model()
    with pytest.raises(RuntimeError):
        m.predict([[1]])
    if model is OneClassSVM:
        m.fit([[-1], [1]])
    else:
        m.fit([[-1], [1]], [-1, 1])
    with pytest.raises(ValueError):
        m.predict([[1, 2]])
    with pytest.raises(ValueError):
        m.predict([[np.nan]])


@pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial"])
def test_kernel_matrix(kernel):
    X = np.array([[1.0, 2.0], [-1.0, 3.0]])
    Z = np.array([[3.0, 4.0], [0.0, 1.0]])
    expected = [[kernel_value(x, z, kernel, sigma=0.8, degree=3) for z in Z] for x in X]
    np.testing.assert_allclose(kernel_matrix(X, Z, kernel, 0.8, 3), expected, atol=1e-14)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial"])
def test_weighted_support_prediction(kernel):
    X = np.array([[-3], [-2], [-1], [1], [2], [3]], dtype=float)
    m = WeightedSVM(kernel=kernel).fit(X, [-1, -1, -1, 1, 1, 1])
    Z = np.linspace(-4, 4, 20)[:, None]
    expected = kernel_matrix(Z, X, kernel, 1.0, 2) @ m.dual_coef_ + m.intercept_
    np.testing.assert_allclose(m.decision_function(Z), expected, atol=1e-13)
    np.testing.assert_array_equal(m.support_indices_, np.flatnonzero(m.dual_coef_))


@pytest.mark.parametrize("model", [BinarySVM, EpsilonSVR])
@pytest.mark.parametrize("kwargs", [{"C": np.nan}, {"tol": np.inf}])
def test_invalid_scalar_settings(model, kwargs):
    with pytest.raises(ValueError):
        model(**kwargs)


@pytest.mark.parametrize("model", [NuSVC, NuSVR, OneClassSVM, WeightedSVM,
                                    LeastSquaresSVM, BinarySVM, EpsilonSVR])
def test_unused_linear_parameters(model):
    X = [[-2], [-1], [1], [2]]
    y = [-1, -1, 1, 1]
    m = model(kernel="linear", sigma=None, degree=None)
    ref = model(kernel="linear")
    if model is OneClassSVM:
        m.fit(X)
        ref.fit(X)
    else:
        m.fit(X, y)
        ref.fit(X, y)
    np.testing.assert_array_equal(m.predict(X), ref.predict(X))


@pytest.mark.parametrize("model", [NuSVC, NuSVR, OneClassSVM, WeightedSVM,
                                    LeastSquaresSVM])
def test_unused_polynomial_sigma(model):
    X = [[-2], [-1], [1], [2]]
    y = [-1, -1, 1, 1]
    m = model(kernel="polynomial", sigma=None)
    ref = model(kernel="polynomial")
    if model is OneClassSVM:
        m.fit(X)
        ref.fit(X)
    else:
        m.fit(X, y)
        ref.fit(X, y)
    np.testing.assert_array_equal(m.predict(X), ref.predict(X))


@pytest.mark.parametrize("label", [float("nan"), float("inf"), np.float32("nan"), None])
def test_invalid_binary_labels(label):
    with pytest.raises(ValueError, match="Labels must be finite"):
        BinarySVM().fit([[-1], [1]], [0, label])


def test_zero_curvature_step():
    from nu_svm import _solve

    K = np.zeros((4, 4))
    sign = np.array([1, 1, -1, -1])
    linear = np.array([0.0, 1e-7, 0.0, 0.0])
    a, _, _, iterations = _solve(K, np.arange(4), sign, linear,
                                  1e9, 1e9, 1e-9, 1)
    np.testing.assert_array_equal(a, [1e9, 0, 5e8, 5e8])
    assert iterations == 1


def test_small_positive_curvature():
    from nu_svm import _solve

    K = np.diag([1e-16, 1e-16, 0.0, 0.0])
    sign = np.array([1, 1, -1, -1])
    linear = np.array([0.0, 5e-17, 0.0, 0.0])
    a, _, _, iterations = _solve(K, np.arange(4), sign, linear,
                                  1.0, 1.0, 1e-20, 1)
    np.testing.assert_allclose(a, [0.75, 0.25, 0.5, 0.5], atol=1e-14)
    assert iterations == 1


def test_invalid_relevant_kernel_parameter():
    from kernels import check_kernel

    with pytest.raises(ValueError):
        check_kernel("rbf", None, 2)
    with pytest.raises(ValueError):
        check_kernel("polynomial", 1.0, None)
    check_kernel("rbf", 1.0, None)
