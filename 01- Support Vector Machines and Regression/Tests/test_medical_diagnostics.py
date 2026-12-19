import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from medical_diagnostics import diagnostics, diagnostic_tables
from svm import BinarySVM
from svr import EpsilonSVR
from primal_svm import LeastSquaresSVM, PrimalSVM
from direct_multiclass_svm import CrammerSingerSVM


def test_hard_margin_diagnostics():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    m = BinarySVM(C=None).fit(X, y)
    row = diagnostics(m, y)[0]
    for key in ("kkt_violation", "constraint_residual", "primal_feasibility", "primal_dual_gap"):
        assert abs(row[key]) < 1e-10


def test_epsilon_diagnostics():
    X = np.linspace(-2.0, 2.0, 12)[:, None]
    y = X[:, 0] ** 2
    m = EpsilonSVR(C=0.5, epsilon=0.2, kernel="linear").fit(X, y)
    row = diagnostics(m, y)[0]
    assert row["constraint_residual"] < 1e-10
    assert row["epsilon"] == 0.2
    np.testing.assert_allclose(row["relative_gap"], m.relative_gap_)


def test_least_squares_diagnostics():
    X = np.linspace(-2.0, 2.0, 20)[:, None]
    y = X[:, 0] ** 2
    for kernel in ("linear", "rbf"):
        m = LeastSquaresSVM(C=0.5, kernel=kernel).fit(X, y)
        row = diagnostics(m, y)[0]
        assert abs(row["primal_dual_gap"]) < 1e-10
        assert row["constraint_residual"] < 1e-10
        assert row["stationarity_residual"] < 1e-10
        assert row["condition_number"] >= 1.0


def test_admm_diagnostics():
    X = np.linspace(-2.0, 2.0, 20)[:, None]
    y = X[:, 0] ** 2
    for loss in ("hinge", "squared_hinge", "epsilon", "squared_epsilon"):
        target = (X[:, 0] > 0).astype(int) if "hinge" in loss else y
        m = PrimalSVM(C=0.5, loss=loss).fit(X, target)
        row = diagnostics(m, target)[0]
        assert row["constraint_residual"] < 1e-10
        assert row["stationarity_residual"] < 1e-5
        assert row["complementarity_residual"] < 1e-6
        assert ("epsilon" in row) == ("epsilon" in loss)


def test_joint_diagnostics():
    X = np.array([[-2.0], [-1.5], [-0.1], [0.1], [1.5], [2.0]])
    y = np.repeat([0, 1, 2], 2)
    m = CrammerSingerSVM(C=0.5).fit(X, y)
    row = diagnostics(m, y)[0]
    assert row["constraint_residual"] < 1e-10
    assert row["stationarity_residual"] < 1e-10
    assert row["complementarity_residual"] < 1e-6


def test_diagnostic_tables_keep_numeric_values():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    m = BinarySVM(C=None).fit(X, y)
    ls = LeastSquaresSVM().fit(X, y)
    rows = [dict(model="Hard margin", **diagnostics(m, y)[0]),
            dict(model="Least squares", **diagnostics(ls, y)[0])]
    tables = diagnostic_tables(pd.DataFrame(rows))
    assert list(tables["SMO"].index) == ["Hard margin"]
    assert list(tables["Least squares"].index) == ["Least squares"]
    assert np.isnan(tables["Model characteristics"].loc["Least squares", "support_fraction"])
