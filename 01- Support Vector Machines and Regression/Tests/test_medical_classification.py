import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import f1_score


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from medical_classification import (MulticlassMargins, calibrate_pairs, classification_report,
                                    fit_hard_margin, hard_margin_scores, hard_margin_cv,
                                    paired_macro_f1, classification_permutation_importance,
                                    fit_classifier)
from medical_data import fit_scaler, transform


def test_binary_margin_reference():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(int)
    T = rng.normal(size=(20, 4))
    model = MulticlassMargins("c", "ovo", C=0.5, kernel="rbf", sigma=2.0).fit(X, y)
    ref = SVC(C=0.5, gamma=1 / 8, tol=1e-7).fit(X, y)
    np.testing.assert_allclose(model.pair_scores(T)[:, 0], ref.decision_function(T), atol=2e-5)


def test_probability_coupling():
    rng = np.random.default_rng(4)
    X = np.concatenate([rng.normal(i, 0.3, (25, 2)) for i in range(3)])
    y = np.repeat(np.arange(3), 25)
    fit = np.concatenate([np.arange(i * 25, i * 25 + 15) for i in range(3)])
    cal = np.setdiff1d(np.arange(len(X)), fit)
    model = MulticlassMargins("c", "ovo", C=0.5, kernel="rbf", sigma=1.0).fit(X[fit], y[fit])
    for method in ("sigmoid", "platt", "isotonic"):
        p = calibrate_pairs(model, X[cal], y[cal], X[cal], method)
        assert p.shape == (30, 3)
        assert np.all(p >= 0)
        np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_constant_prediction_mcc():
    y = np.array([0, 0, 1, 1])
    pred = np.zeros(4, dtype=int)
    scores = np.full((4, 2), 0.5)
    report = classification_report(y, pred, scores, np.array([0, 1]))
    assert report["multiclass_mcc"] == 0.0


def test_hard_margin_shared_scores():
    X = np.array([[-3.0, 0.0], [-2.0, 0.0], [0.0, 3.0], [0.0, 2.0],
                  [3.0, 0.0], [2.0, 0.0]])
    y = np.repeat([1, 2, 3], 2)
    train = np.array([0, 2, 4])
    test = np.array([1, 3, 5])
    scaler = fit_scaler(X[train])
    classes, models = fit_hard_margin(transform(X[train], scaler), y[train])
    scores = hard_margin_scores(transform(X[test], scaler), classes, models)
    np.testing.assert_array_equal(classes[scores.argmax(axis=1)], y[test])
    _, pred, _, _ = hard_margin_cv(X, y, [(train, test), (test, train)])
    np.testing.assert_array_equal(pred, y)


def test_paired_identical_classification():
    y = np.tile(np.arange(3), 10)
    result = paired_macro_f1(y, {"base": y, "same": y.copy()}, "base", n_boot=10)
    np.testing.assert_allclose(result[["delta", "lower", "upper"]], 0.0)


def test_permutation_on_held_out_rows():
    rng = np.random.default_rng(15)
    X = rng.normal(size=(30, 3))
    y = (X[:, 0] > 0).astype(int)
    train, test = np.arange(20), np.arange(20, 30)
    parameters = {"family": "c", "strategy": "ovo", "kernel": "linear", "C": 0.5}
    name = "C-SVC linear ovo"
    selection = pd.DataFrame([{"model": name, "fold": 0, "parameters": parameters}])
    scaler = fit_scaler(X[train])
    X_train = transform(X[train], scaler)
    X_test = transform(X[test], scaler)
    model = fit_classifier(X_train, y[train], parameters, 42)
    prediction = model.predict(X_test)
    cv = {"folds": [(train, test)], "selections": selection,
          "predictions": {name: np.r_[model.predict(X_train), prediction]}}
    scores = classification_permutation_importance(X, y, cv)["permutation"]
    permuted = X_test.copy()
    permuted[:, 0] = X_test[np.random.default_rng(42).permutation(len(test)), 0]
    expected = (f1_score(y[test], prediction, average="macro", zero_division=0)
                - f1_score(y[test], model.predict(permuted), average="macro", zero_division=0))
    assert len(scores) == X.shape[1]
    np.testing.assert_allclose(scores[0]["delta_macro_f1"], expected)
