import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from medical_data import fit_scaler, transform
from medical_regression import (fit_regression_partition, fit_regressor, regression_grid,
                                grouped_regression, matched_training_rows,
                                paired_psu_jackknife, regression_predict)


def test_grouped_regression_splits():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(100, 7))
    y = 2 * X[:, 0] + rng.normal(0, 0.1, len(X))
    groups = np.repeat(np.arange(10), 10)
    r = grouped_regression(X, y, groups, np.ones(len(y)), regression_grid()["LS-SVM linear"], max_train=30)
    for (train, test), used in zip(r["folds"], r["train_indices"]):
        assert not set(groups[train]) & set(groups[test])
        assert set(used) <= set(train)
        assert len(used) == 30
    np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in r["folds"]])), np.arange(len(y)))
    assert np.isfinite(r["prediction"]).all()


def test_regression_full_training():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(100, 7))
    y = X[:, 0] + X[:, 2]
    groups = np.repeat(np.arange(10), 10)
    r = grouped_regression(X, y, groups, np.ones(len(y)), regression_grid()["LS-SVM linear"], max_train=None)
    for (train, _), used in zip(r["folds"], r["train_indices"]):
        np.testing.assert_array_equal(used, train)
    assert r["metrics"]["mae"] < 0.2


def test_shared_regression_partition():
    rng = np.random.default_rng(15)
    X = rng.normal(size=(50, 7))
    y = 2 * X[:, 0] + X[:, 1]
    train, test = np.arange(40), np.arange(40, 50)
    weights = np.ones(len(y))
    parameters = regression_grid()["LS-SVM linear"][0]
    pred, _, _, _, target = fit_regression_partition(X, y, weights, train, X[test], parameters, 42, None)
    scaler = fit_scaler(X[train])
    mean, sd = y[train].mean(), y[train].std()
    model, _ = fit_regressor(transform(X[train], scaler), (y[train] - mean) / sd, parameters, 42)
    expected = mean + sd * model.predict(transform(X[test], scaler))
    np.testing.assert_allclose(pred, expected, atol=1e-12)
    np.testing.assert_allclose(target, (y[train] - mean) / sd)
    y[test] += 1000
    pred2, *_ = fit_regression_partition(X, y, weights, train, X[test], parameters, 42, None)
    np.testing.assert_array_equal(pred, pred2)


def test_matched_subsample():
    train = np.arange(50, 200)
    a = matched_training_rows(train, 30, 42)
    b = matched_training_rows(train, 30, 42)
    np.testing.assert_array_equal(a, b)
    assert len(np.unique(a)) == 30
    assert set(a) <= set(train)


def test_regression_families():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 7))
    y = X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(0.0, 0.15, len(X))
    y = (y - y.mean()) / y.std()
    for candidates in regression_grid().values():
        for options in candidates:
            model, mapper = fit_regressor(X, y, options, 42, np.linspace(0.5, 1.5, len(X)))
            pred = regression_predict(model, mapper, X[:10])
            assert pred.shape == (10,)
            assert np.isfinite(pred).all()


def test_paired_identical_regression():
    y = np.tile(np.arange(3), 10)
    result = paired_psu_jackknife(y, {"base": y, "same": y.copy()}, "base", np.ones(30),
                                  np.repeat([1, 2, 3], 10), np.tile(np.repeat([1, 2], 5), 3))
    np.testing.assert_allclose(result[["delta_mae", "se", "lower", "upper"]], 0.0)

