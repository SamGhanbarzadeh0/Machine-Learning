import math
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix as ref_confusion

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from baselines import LeastSquaresLinearClassifier
from feature_maps import quadratic_map_3d, center_embedding
from kernels import kernel_matrix
from metrics import confusion_matrix
from multiclass import MultiClassSVM
from nu_svm import NuSVC, NuSVR
from optimization import solve_lp_2d, solve_qp_2d
from svm import BinarySVM
from svr import EpsilonSVR
import report_evaluation as report
from svgplot import regression_svg


@ pytest.mark.parametrize("degree", [0, -1, 1.5, None])
def test_homogeneous_degree(degree):
    with pytest.raises(ValueError):
        center_embedding([1, 2], [[2, 1]], "polynomial", degree=degree, homogeneous=True)


def test_quadratic_inner_product():
    X = np.random.default_rng(42).normal(size=(20, 2))
    Z = np.array([quadratic_map_3d(x) for x in X])
    np.testing.assert_allclose(Z @ Z.T, (X @ X.T) ** 2, atol=1e-13)


@ pytest.mark.parametrize("strategy", ["ovo", "ovr"])
@ pytest.mark.parametrize("label", [None, np.nan, np.inf])
def test_multiclass_labels(strategy, label):
    with pytest.raises(ValueError):
        MultiClassSVM(strategy).fit([[-1], [0], [1]], [0, label, 1])


@ pytest.mark.parametrize("model", [BinarySVM, EpsilonSVR, LeastSquaresLinearClassifier])
@ pytest.mark.parametrize("value", [np.nan, np.inf])
def test_prediction_finite(model, value):
    fitted = model().fit([[-1], [1]], [-1, 1])
    with pytest.raises(ValueError):
        fitted.predict([[value]])


def test_baseline_inputs():
    with pytest.raises(ValueError):
        LeastSquaresLinearClassifier(ridge=np.nan)
    with pytest.raises(ValueError):
        LeastSquaresLinearClassifier().fit([[np.inf], [1]], [-1, 1])
    with pytest.raises(ValueError):
        LeastSquaresLinearClassifier().fit([[-1], [1]], [-1, np.nan])
    with pytest.raises(RuntimeError):
        LeastSquaresLinearClassifier().predict([[1]])
    fitted = LeastSquaresLinearClassifier().fit([[-1], [1]], [-1, 1])
    with pytest.raises(ValueError):
        fitted.predict([[1, 2]])


@ pytest.mark.parametrize("model", [NuSVC, NuSVR])
@ pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial"])
def test_nu_sparse_prediction(model, kernel):
    X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    m = model(kernel=kernel).fit(X, [-1, -1, -1, 1, 1, 1])
    Z = np.linspace(-4, 4, 20)[:, None]
    expected = kernel_matrix(Z, X, kernel, 1.0, 2) @ m.dual_coef_ + m.intercept_
    f = m.decision_function(Z) if model is NuSVC else m.predict(Z)
    np.testing.assert_allclose(f, expected, atol=1e-13)


def test_empty_nu_support():
    m = NuSVR().fit([[0], [0]], [2, 2])
    np.testing.assert_allclose(m.predict([[1], [2]]), [2, 2])


@ pytest.mark.parametrize("q", [-0.1, 1.1, np.nan])
def test_quantile_bounds(q):
    with pytest.raises(ValueError):
        report.quantile([1, 2], q)


def test_quantile_values():
    with pytest.raises(ValueError):
        report.quantile([], 0.5)
    with pytest.raises(ValueError):
        report.quantile([1, np.inf], 0.5)
    assert report.quantile([0, 1, 2, 3], 0.25) == 0.75


@ pytest.mark.parametrize("fn", [confusion_matrix, report.confusion_by_class])
def test_unknown_confusion_label(fn):
    with pytest.raises(ValueError):
        fn([0, 1], [0, 2], [0, 1])


def test_classification_metrics():
    y, pred, scores = [0, 1, 1, 0, 1], [0, 1, 0, 0, 1], [0.2, 0.8, 0.2, 0.1, 0.8]
    r = report.extended_classification(y, pred, [0, 1], decision_scores=scores)
    np.testing.assert_array_equal(r["confusion_matrix"], ref_confusion(y, pred))
    assert math.isclose(r["roc_auc"], roc_auc_score(y, scores))
    assert math.isclose(r["average_precision"], average_precision_score(y, scores))
    assert "roc_note" in r


def test_regression_metrics():
    r = report.extended_regression([1, 2, 3], [1, 2, 3])
    assert r["r2"] == 1 and r["rmse"] == 0
    assert "adjusted_r2_note" in r


@ pytest.mark.parametrize("solver", [solve_lp_2d, solve_qp_2d])
@ pytest.mark.parametrize("kwargs", [{"A": [[np.nan, 0]], "b": [1]}, {"lb": [0, np.inf]}, {"Aeq": [1, 0], "beq": np.nan}])
def test_optimization_finite(solver, kwargs):
    settings = dict(f=[1, 1], A=[], b=[], lb=[0, 0], ub=[1, 1])
    settings.update(kwargs)
    if solver is solve_qp_2d:
        settings["H"] = [[2, 0], [0, 2]]
    with pytest.raises(ValueError):
        solver(** settings)


def test_regression_svg_dimension(tmp_path):
    with pytest.raises(ValueError):
        regression_svg(tmp_path / "reg.svg", [[0]], [1], [[1, 2]], [1])


def test_figure_rewrite(tmp_path):
    plt = report._take_figures_backend()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    paths = report._write_figure(fig, tmp_path, "test")
    original = Path(paths[1]).read_bytes()
    ax.plot([0, 1], [1, 0])
    assert report._write_figure(fig, tmp_path, "test") == paths
    assert Path(paths[1]).read_bytes() != original
    plt.close(fig)


@ pytest.mark.parametrize("units", ["", "kg"])
def test_units_and_constant_target(tmp_path, monkeypatch, units):
    labels = []
    annotations = []

    def capture(fig, directory, basename):
        for ax in fig.axes:
            labels.extend([ax.get_xlabel(), ax.get_ylabel()])
            annotations.extend(text.get_text() for text in ax.texts)
            legend = ax.get_legend()
            if legend:
                annotations.extend(text.get_text() for text in legend.get_texts())
        return []

    monkeypatch.setattr(report, "_write_figure", capture)
    report.visualize_observed_predicted([1, 1], [1, 2], "Test", units, tmp_path, "obs")
    report.visualize_residuals([1, 1], [1, 2], "Test", units, tmp_path, "res")
    assert all(label == label.strip() for label in labels)
    lines = [line for text in annotations for line in text.splitlines()]
    assert all(line == line.strip() for line in lines)
    suffix = f" {units}" if units else ""
    assert f"MAE = 0.50{suffix}" in lines
    assert f"RMSE = {math.sqrt(0.5):.2f}{suffix}" in lines
    assert f"Mean bias = 0.50{suffix}" in lines
    assert "R² = undefined" in lines
