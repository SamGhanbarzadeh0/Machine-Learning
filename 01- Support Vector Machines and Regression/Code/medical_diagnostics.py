"""Optimality conditions and numerical diagnostics for fitted support vector models."""

import numpy as np

from direct_multiclass_svm import CrammerSingerSVM, WeightedSVM
from kernels import kernel_matrix
from nu_svm import NuSVC, NuSVR
from primal_svm import PrimalSVM, LeastSquaresSVM, margin_loss
from svm import BinarySVM
from svr import EpsilonSVR


def diagnostics(model, y):
    """Evaluate the conditions of the fitted objective on its training data."""
    if hasattr(model, "models_"):
        rows = []
        for class_a, class_b, component in model.models_:
            keep = np.ones(len(y), dtype=bool) if class_a is None else (y == class_a) | (y == class_b)
            target = (y[keep] == class_b).astype(int)
            if isinstance(component, LeastSquaresSVM):
                target = 2 * target - 1
            rows.extend(diagnostics(component, target))
        return rows

    y = np.asarray(y)
    X = np.asarray(model.X_)
    row = {}
    for name in ("n_iter_", "n_updates_", "kkt_violation_", "constraint_residual_",
                 "primal_dual_gap_", "primal_residual_", "dual_residual_",
                 "active_fraction_", "converged_", "epsilon_"):
        if hasattr(model, name):
            row[name.rstrip("_")] = getattr(model, name)
    if hasattr(model, "support_indices_"):
        row["support_fraction"] = len(model.support_indices_) / len(X)
    primal = getattr(model, "primal_objective_", None)

    if isinstance(model, BinarySVM):
        row["solver"] = "SMO"
        alpha = np.asarray(model.alpha_)
        labels = np.asarray(model.y_)
        K = kernel_matrix(X, X, model.kernel, model.sigma, model.degree)
        signed = alpha * labels
        norm2 = signed @ K @ signed
        margin = labels * (K @ signed + model.intercept_)
        row["kkt_violation"] = model.kkt_violation()
        cap_error = 0.0 if model.C is None else max(0.0, float((alpha - model.C).max()))
        row["constraint_residual"] = max(abs(signed.sum()), max(0.0, -alpha.min()), cap_error)
        slack = np.maximum(1 - margin, 0.0)
        if model.C is None:
            row["primal_feasibility"] = slack.max()
            # rescale the separating plane to obtain a feasible hard-margin upper bound
            if margin.min() > 0:
                primal = 0.5 * norm2 * max(1.0, 1 / margin.min()) ** 2
        else:
            primal = 0.5 * norm2 + model.C * slack.sum()
        if primal is not None:
            row["primal_dual_gap"] = primal - model.dual_objective_

    elif isinstance(model, EpsilonSVR):
        row["solver"] = "SMO"
        alpha = np.asarray(model.alpha_)
        alpha_star = np.asarray(model.alpha_star_)
        caps = np.asarray(model.C_i_)
        equality_error = abs((alpha - alpha_star).sum())
        row["constraint_residual"] = max(
            equality_error, 0.0, -alpha.min(), -alpha_star.min(),
            (alpha - caps).max(), (alpha_star - caps).max()
        )
        row["epsilon"] = model.epsilon

    elif isinstance(model, (NuSVC, NuSVR, WeightedSVM)):
        row["solver"] = "SMO"
        if isinstance(model, (NuSVC, NuSVR)):
            row["nu"] = model.nu

    elif isinstance(model, CrammerSingerSVM):
        row["solver"] = "Joint"
        labels = np.searchsorted(model.classes_, y)
        dual = model.dual_coef_
        design = np.column_stack((X, np.ones(len(X))))
        coefficients = np.vstack((model.coef_.T, model.intercept_))
        row["stationarity_residual"] = np.max(abs(coefficients - design.T @ dual))
        scores = model.decision_function(X)
        margin_error = model.cost_[labels] + scores - scores[np.arange(len(X)), labels, None]
        beta = -dual.copy()
        beta[np.arange(len(X)), labels] = 0.0
        slack = model.slack_
        row["complementarity_residual"] = max(
            np.max(abs(beta * (slack[:, None] - margin_error))),
            np.max(abs((model.caps_ - beta.sum(axis=1)) * slack)))

    elif isinstance(model, PrimalSVM):
        row["solver"] = "ADMM"
        alpha = model.dual_coef_
        classification = model.loss in ("hinge", "squared_hinge")
        squared = model.loss.startswith("squared")
        labels = np.where(y == model.classes_[1], 1.0, -1.0) if classification else np.ones(len(y))
        signed = alpha * labels
        residual = 1 - labels * model.decision_function(X) if classification else y - model.predict(X)
        bias = model.intercept_ if model.penalize_intercept else 0.0
        row["stationarity_residual"] = max(np.max(abs(model.coef_ - X.T @ signed)), abs(bias - signed.sum()))
        domain = max(0.0, -alpha.min()) if classification else 0.0
        if not squared:
            domain = max(domain, np.max(abs(alpha)) - model.C)
        row["constraint_residual"] = max(domain, 0.0 if model.penalize_intercept else abs(signed.sum()))
        conjugate = np.zeros(len(alpha)) if classification else model.epsilon * abs(alpha)
        if squared:
            conjugate = conjugate + alpha ** 2 / (4 * model.C)
        loss = model.C * margin_loss(residual, model.loss, model.epsilon)
        row["complementarity_residual"] = np.max(abs(loss + conjugate - alpha * residual))
        if not classification:
            row["epsilon"] = model.epsilon

    elif isinstance(model, LeastSquaresSVM):
        row["solver"] = "Least squares"
        alpha = model.dual_coef_
        K = kernel_matrix(X, X, model.kernel, model.sigma, model.degree)
        # the free-intercept dual requires zero-sum coefficients
        feasible = alpha - alpha.mean()
        dual = y @ feasible - 0.5 * (feasible @ K @ feasible + feasible @ feasible / model.C)
        row["primal_dual_gap"] = primal - dual
        row["constraint_residual"] = abs(alpha.sum())
        residual = y - model.predict(X)
        row["stationarity_residual"] = max(
            model.dual_residual_, np.max(abs(alpha / model.C - residual))
        )
        row["condition_number"] = model.condition_
        row.pop("dual_residual", None)

    if primal is not None and "primal_dual_gap" in row:
        row["relative_gap"] = row["primal_dual_gap"] / (1 + abs(primal))
    return [row]


def diagnostic_tables(solvers):
    """Separate optimality conditions from model characteristics."""
    groups = [
        ("SMO", ["kkt_violation", "constraint_residual", "primal_feasibility",
                 "primal_dual_gap", "relative_gap"]),
        ("Joint", ["constraint_residual", "stationarity_residual", "complementarity_residual",
                   "primal_dual_gap", "relative_gap"]),
        ("ADMM", ["primal_residual", "dual_residual", "constraint_residual",
                  "stationarity_residual", "complementarity_residual", "primal_dual_gap", "relative_gap"]),
        ("Least squares", ["constraint_residual", "stationarity_residual", "primal_dual_gap",
                           "relative_gap", "condition_number"]),
    ]
    tables = {}
    for family, columns in groups:
        selected = solvers.loc[solvers.solver == family]
        if not selected.empty:
            maximum = selected.groupby("model").max(numeric_only=True)
            table = maximum.reindex(columns=columns).dropna(axis=1, how="all")
            tables[family] = table
    columns = ["support_fraction", "active_fraction", "epsilon", "nu"]
    maximum = solvers.groupby("model").max(numeric_only=True)
    tables["Model characteristics"] = maximum.reindex(columns=columns).dropna(axis=1, how="all")
    return tables
