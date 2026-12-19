import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.svm import SVC, SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

import support_vector_methods as svm
from kernel_approximation import NystromFeatures, RandomFourierFeatures
from kernels import kernel_matrix
from primal_svm import PrimalSVM


def test_full_nystrom():
    X = np.random.default_rng(5).normal(size=(25, 3))
    Z = NystromFeatures(25, 0.8, 2).fit(X).transform(X)
    K = kernel_matrix(X, X, "rbf", 0.8, None)
    np.testing.assert_allclose(Z @ Z.T, K, atol=1e-10)


def test_nystrom_reference():
    X = np.random.default_rng(4).normal(size=(40, 3))
    Z = NystromFeatures(12, 0.7, 8).fit(X)
    ref = Nystroem(gamma=1 / (2 * 0.7 ** 2), n_components=12)
    ref.fit(Z.landmarks_)
    A = Z.transform(X)
    B = ref.transform(X)
    np.testing.assert_allclose(A @ A.T, B @ B.T, atol=1e-10)


def test_duplicate_landmarks():
    X = np.ones((8, 2))
    model = NystromFeatures(8, random_state=3).fit(X)
    Z = model.transform(X)
    assert Z.shape == (8, 1)
    np.testing.assert_allclose(Z @ Z.T, np.ones((8, 8)), atol=1e-12)


def test_nystrom_projection():
    X = np.random.default_rng(7).normal(size=(30, 2))
    model = NystromFeatures(8, 0.9, 3).fit(X)
    K = kernel_matrix(X, X, "rbf", 0.9, None)
    Z = model.transform(X)
    assert np.linalg.eigvalsh(K - Z @ Z.T).min() > -1e-10
    assert np.max(np.sum(Z ** 2, axis=1)) <= 1 + 1e-10


def test_fourier_reference():
    X = np.random.default_rng(6).normal(size=(35, 3))
    model = RandomFourierFeatures(120, 0.8, 9).fit(X)
    ref = RBFSampler(gamma=1 / (2 * 0.8 ** 2), n_components=120)
    ref.fit(X)
    ref.random_weights_ = model.weights_
    ref.random_offset_ = model.offset_
    np.testing.assert_allclose(model.transform(X), ref.transform(X), atol=1e-14)


def test_fourier_kernel_expectation():
    X = np.random.default_rng(6).normal(size=(20, 3))
    Z = RandomFourierFeatures(20000, 0.8, 7).fit(X).transform(X)
    K = kernel_matrix(X, X, "rbf", 0.8, None)
    assert np.linalg.norm(Z @ Z.T - K) / np.linalg.norm(K) < 0.035


@pytest.mark.parametrize("map_class", [NystromFeatures, RandomFourierFeatures])
def test_fit_transform(map_class):
    X = np.random.default_rng(4).normal(size=(30, 3))
    model = map_class(12, 0.8, 7).fit(X)
    np.testing.assert_array_equal(model.transform(X), map_class(12, 0.8, 7).fit(X).transform(X))
    np.testing.assert_allclose(model.transform(X[:5]), model.transform(X)[:5], atol=1e-13)
    with pytest.raises(ValueError):
        model.transform(np.ones((3, 4)))
    with pytest.raises(RuntimeError):
        map_class().transform(X)
    with pytest.raises(ValueError):
        model.fit(np.full((3, 3), np.nan))
    with pytest.raises(ValueError):
        map_class(0).fit(X)
    with pytest.raises(ValueError):
        map_class(3, sigma=0.0).fit(X)


@pytest.mark.parametrize("loss", ["hinge", "epsilon"])
def test_full_rank_primal_predictions(loss):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(45, 2))
    T = rng.normal(size=(20, 2))
    y = np.sin(X[:, 0]) + X[:, 1] ** 2
    C = 1.0
    if loss == "hinge":
        y = (y > 0.5).astype(int)
        ref = SVC(C=C, gamma=0.5, tol=1e-10).fit(X, y)
    else:
        ref = SVR(C=C, epsilon=0.1, gamma=0.5, tol=1e-10).fit(X, y)
    features = NystromFeatures(len(X), 1.0, 3).fit(X)
    model = PrimalSVM(C=C, loss=loss, epsilon=0.1, tol=1e-8).fit(features.transform(X), y)
    scores = model.decision_function(features.transform(T))
    target = ref.decision_function(T) if loss == "hinge" else ref.predict(T)
    np.testing.assert_allclose(scores, target, atol=5e-5)


@pytest.mark.parametrize("map_class", [NystromFeatures, RandomFourierFeatures])
@pytest.mark.parametrize("n_components", [True, np.bool_(False), 2.5])
def test_invalid_component_count(map_class, n_components):
    with pytest.raises(ValueError, match="positive integer"):
        map_class(n_components).fit(np.ones((5, 2)))


@pytest.mark.parametrize("map_class", [NystromFeatures, RandomFourierFeatures])
def test_empty_training_sample(map_class):
    with pytest.raises(ValueError, match="at least one observation"):
        map_class(2).fit(np.empty((0, 2)))


@pytest.mark.parametrize("map_class", [NystromFeatures, RandomFourierFeatures])
def test_transform_nonfinite(map_class):
    model = map_class(2, random_state=3).fit(np.eye(2))
    with pytest.raises(ValueError, match="finite feature matrix"):
        model.transform(np.array([[np.nan, 0.0]]))
    assert model.transform(np.empty((0, 2))).shape == (0, 2)


def test_landmark_count_exceeds_sample():
    with pytest.raises(ValueError, match="landmark count"):
        NystromFeatures(4).fit(np.eye(3))


@pytest.mark.parametrize("rtol", [None, "0.1", 0.0, -0.1, 1.0, np.nan, np.inf])
def test_invalid_eigenvalue_tolerance(rtol):
    with pytest.raises(ValueError, match="rtol"):
        NystromFeatures(2, rtol=rtol).fit(np.eye(3))


def test_feature_map_exports():
    assert svm.NystromFeatures is NystromFeatures
    assert svm.RandomFourierFeatures is RandomFourierFeatures
    assert "NystromFeatures" in svm.__all__
    assert "RandomFourierFeatures" in svm.__all__
