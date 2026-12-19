import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from probabilistic_svm import PlattScaling, IsotonicCalibration, pairwise_coupling, sigmoid


def test_sigmoid_extremes():
    np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])


def test_platt_reference():
    rng = np.random.default_rng(42)
    s = rng.normal(size=200)
    y = rng.binomial(1, sigmoid(1.7 * s - 0.6))
    model = PlattScaling().fit(s, y)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    Z = np.column_stack((s, np.ones(len(s))))

    def objective(theta):
        z = Z @ theta
        return np.sum(np.logaddexp(0.0, z) - t * z)

    def gradient(theta):
        return Z.T @ (sigmoid(Z @ theta) - t)

    ref = minimize(objective, np.zeros(2), jac=gradient, method="BFGS", tol=1e-8)
    np.testing.assert_allclose([model.slope_, model.intercept_], ref.x, atol=1e-7)
    assert model.gradient_norm_ <= model.tol


def test_platt_constant_scores():
    y = [0, 0, 0, 1]
    model = PlattScaling().fit([2, 2, 2, 2], y)
    expected = (3 / 5 + 2 / 3) / 4
    np.testing.assert_allclose(model.predict([2, 3]), expected)
    assert model.slope_ == 0


def test_platt_separation():
    s = np.arange(-4, 4)
    model = PlattScaling().fit(s, (s >= 0).astype(int))
    p = model.predict(s)
    assert np.all(np.diff(p) > 0)
    assert np.all((p > 0) & (p < 1))


def test_isotonic_pooling():
    model = IsotonicCalibration().fit([0, 1, 2, 3], [0, 1, 0, 1])
    np.testing.assert_allclose(model.predict([-1, 0, 1, 2, 3, 4]), [0, 0, 0.5, 0.5, 1, 1])


def test_isotonic_reference_with_ties():
    rng = np.random.default_rng(42)
    s = rng.integers(-5, 6, 100)
    y = rng.binomial(1, sigmoid(s / 2))
    grid = np.linspace(-7, 7, 101)
    model = IsotonicCalibration().fit(s, y)
    ref = IsotonicRegression(out_of_bounds="clip").fit(s, y)
    np.testing.assert_allclose(model.predict(grid), ref.predict(grid), atol=1e-12)


def test_isotonic_constant_scores():
    model = IsotonicCalibration().fit([2, 2, 2], [0, 1, 1])
    np.testing.assert_allclose(model.predict([1, 2, 3]), 2 / 3)


def test_coupling_recovers_consistent_probabilities():
    p = np.array([0.5, 0.3, 0.15, 0.05])
    r = p[:, None] / (p[:, None] + p[None, :])
    np.testing.assert_allclose(pairwise_coupling(r), p, atol=1e-12)


def test_coupling_binary():
    np.testing.assert_allclose(pairwise_coupling([[0, 0.2], [0.8, 0]]), [0.2, 0.8])


def test_coupling_inconsistent_reference():
    r = np.array([[0, 0.8, 0.2], [0.2, 0, 0.7], [0.8, 0.3, 0]])

    def objective(p):
        return sum((r[j, i] * p[i] - r[i, j] * p[j]) ** 2
                   for i in range(3) for j in range(i + 1, 3))

    ref = minimize(objective, np.full(3, 1 / 3), method="SLSQP", bounds=[(0, 1)] * 3,
                   constraints={"type": "eq", "fun": lambda p: p.sum() - 1},
                   options={"ftol": 1e-14})
    assert ref.success
    p = pairwise_coupling(r)
    np.testing.assert_allclose(p, ref.x, atol=1e-7)
    np.testing.assert_allclose(p.sum(), 1)
    assert np.all(p >= 0)
    order = [2, 0, 1]
    np.testing.assert_allclose(pairwise_coupling(r[np.ix_(order, order)]), p[order])


def test_coupling_boundary():
    p = pairwise_coupling([[0, 1], [0, 0]])
    assert np.all(p > 0)
    np.testing.assert_allclose(p, [1 - 1e-7, 1e-7], atol=1e-12)


def test_invalid_calibration_data():
    for model in (PlattScaling(), IsotonicCalibration()):
        with pytest.raises(ValueError):
            model.fit([0, 1], [0, 0])
        with pytest.raises(ValueError):
            model.fit([0, np.nan], [0, 1])
        with pytest.raises(RuntimeError):
            model.predict([0])
    with pytest.raises(ValueError):
        pairwise_coupling([[0, 0.9], [0.9, 0]])


@pytest.mark.parametrize("tol", [0.0, -1e-9, np.nan, np.inf])
def test_invalid_platt_tolerance(tol):
    with pytest.raises(ValueError):
        PlattScaling(tol=tol).fit([0, 1], [0, 1])


@pytest.mark.parametrize("max_iter", [0, -1, True, np.bool_(True), 2.5])
def test_invalid_platt_iteration_limit(max_iter):
    with pytest.raises(ValueError):
        PlattScaling(max_iter=max_iter).fit([0, 1], [0, 1])


def test_missing_calibration_label():
    for model in (PlattScaling(), IsotonicCalibration()):
        with pytest.raises(ValueError):
            model.fit([0, 1, 2], [0, None, 1])


def test_platt_large_separated_sample():
    scores = np.repeat([-1e6, 1e6], 20000)
    y = (scores > 0).astype(int)
    model = PlattScaling().fit(scores, y)
    expected = 1 / 20002
    np.testing.assert_allclose(model.predict([-1e6, 1e6]),
                               [expected, 1 - expected], atol=1e-9)
    assert model.gradient_norm_ <= model.tol
