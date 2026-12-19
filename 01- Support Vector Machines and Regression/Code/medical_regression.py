"""Grouped NHANES regression, uncertainty, and feature analysis."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import KernelCenterer
from sklearn.svm import SVR, NuSVR

from kernel_approximation import NystromFeatures, RandomFourierFeatures
from kernels import kernel_matrix
from medical_data import fit_scaler, transform, replace_feature
from medical_diagnostics import diagnostics
from nu_svm import NuSVR as IndependentNuSVR
from primal_svm import PrimalSVM, LeastSquaresSVM
from report_evaluation import extended_regression
from svr import EpsilonSVR


REGRESSION_SIGMA = 4.0


def regression_grid():
    grids = {}
    penalties = (0.5, 2.0)
    for kernel in ("linear", "polynomial", "rbf"):
        grids[f"Epsilon-SVR {kernel}"] = [
            {"family": "epsilon", "kernel": kernel, "C": C, "epsilon": epsilon}
            for C, epsilon in ((0.5, 0.1), (2.0, 0.05))
        ]
    grids["Weighted RBF SVR"] = [
        {"family": "weighted", "kernel": "rbf", "C": C, "epsilon": 0.05}
        for C in penalties
    ]
    for kernel in ("linear", "rbf"):
        grids[f"Nu-SVR {kernel}"] = [
            {"family": "nu", "kernel": kernel, "C": 0.5, "nu": nu}
            for nu in (0.25, 0.5)
        ]
        grids[f"LS-SVM {kernel}"] = [
            {"family": "ls", "kernel": kernel, "C": C} for C in penalties
        ]
    for loss in ("epsilon", "squared_epsilon"):
        grids[f"Primal {loss}"] = [
            {"family": "primal", "loss": loss, "C": C, "epsilon": 0.05}
            for C in penalties
        ]
    for name, kind in (("Nystrom", "nystrom"), ("Fourier", "fourier")):
        grids[f"{name} SVR"] = [
            {"family": "primal", "loss": "epsilon", "C": C, "epsilon": 0.05,
             "features": (kind, rank)}
            for C, rank in ((0.5, 64), (2.0, 128))
        ]
    return grids


class PolynomialScale:
    def __init__(self, n_features):
        self.scale = np.sqrt(n_features)

    def transform(self, X):
        return X / self.scale


def fit_regressor(X, y, parameters, seed, weights=None):
    options = dict(parameters)
    family = options.pop("family")
    features = options.pop("features", None)
    mapper = None
    if options.get("kernel") == "polynomial":
        mapper = PolynomialScale(X.shape[1])
        X = mapper.transform(X)
    if features is not None:
        kind, rank = features
        feature_map = NystromFeatures if kind == "nystrom" else RandomFourierFeatures
        mapper = feature_map(min(rank, len(X)), sigma=REGRESSION_SIGMA, random_state=seed).fit(X)
        X = mapper.transform(X)
    if family in ("epsilon", "weighted"):
        model = EpsilonSVR(sigma=REGRESSION_SIGMA, tol=1e-3, max_sweeps=400, **options)
        model.fit(X, y, sample_weight=weights if family == "weighted" else None)
    elif family == "nu":
        model = IndependentNuSVR(sigma=REGRESSION_SIGMA, tol=1e-5, **options).fit(X, y)
    elif family == "ls":
        model = LeastSquaresSVM(sigma=REGRESSION_SIGMA, **options).fit(X, y)
    elif family == "primal":
        model = PrimalSVM(tol=1e-5, **options).fit(X, y)
    else:
        raise ValueError("Unknown regression model family.")
    return model, mapper


def regression_predict(model, mapper, X):
    return np.asarray(model.predict(X if mapper is None else mapper.transform(X)))


def matched_training_rows(train, max_train, seed):
    if max_train is None or len(train) <= max_train:
        return train
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(train, size=max_train, replace=False))


def fit_regression_partition(X, y, weights, train, test_X, parameters, seed, max_train):
    train = matched_training_rows(train, max_train, seed)
    scaler = fit_scaler(X[train])
    mean, sd = y[train].mean(), y[train].std()
    X_train = transform(X[train], scaler)
    X_test = transform(test_X, scaler)
    target = (y[train] - mean) / sd
    sample_weights = weights[train] / weights[train].mean()
    start = perf_counter()
    model, mapper = fit_regressor(X_train, target, parameters, seed, sample_weights)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    pred = mean + sd * regression_predict(model, mapper, X_test)
    return pred, model, fit_seconds, perf_counter() - start, target


def weighted_regression(y, pred, weight):
    error = pred - y
    normalized_weights = weight / weight.sum()
    variance = normalized_weights @ (y - normalized_weights @ y) ** 2
    mse = normalized_weights @ error ** 2
    return {
        "mae": normalized_weights @ abs(error),
        "rmse": np.sqrt(mse),
        "r2": 1 - mse / variance,
        "bias": normalized_weights @ error
    }


def paired_psu_jackknife(y, predictions, baseline, weight, strata, psu):
    """Delete-one pseudo-PSU intervals for paired weighted MAE differences."""
    rows = []
    base = abs(predictions[baseline] - y)
    for name, pred in predictions.items():
        error = abs(pred - y) - base
        delta = np.average(error, weights=weight)
        variance = 0.0
        for stratum in np.unique(strata):
            within = strata == stratum
            groups = np.unique(psu[within])
            group_count = len(groups)
            if group_count < 2:
                raise ValueError("A variance stratum contains only one pseudo-PSU.")
            replicate = []
            for group in groups:
                replicate_weights = weight.copy()
                replicate_weights[within] *= group_count / (group_count - 1)
                replicate_weights[within & (psu == group)] = 0.0
                replicate.append(np.average(error, weights=replicate_weights))
            replicate = np.asarray(replicate)
            variance += (group_count - 1) / group_count * np.sum((replicate - replicate.mean()) ** 2)
        se = np.sqrt(variance)
        rows.append({
            "model": name,
            "delta_mae": delta,
            "se": se,
            "lower": delta - 1.96 * se,
            "upper": delta + 1.96 * se
        })
    return pd.DataFrame(rows)


def grouped_regression(X, y, groups, weights, candidates, seed=42, max_train=256):
    """Select parameters within training groups and predict held-out groups."""
    folds = list(GroupKFold(5).split(X, y, groups))
    pred = np.empty(len(y))
    mean_pred = np.empty(len(y))
    rows = []
    solvers = []
    sensitivity = []
    train_indices = []

    def fit_predict(train, test, options):
        return fit_regression_partition(X, y, weights, train, X[test], options, seed, max_train)

    for fold, (train, test) in enumerate(folds):
        inner = list(GroupKFold(3).split(X[train], y[train], groups[train]))
        losses = []
        for i, options in enumerate(candidates):
            errors = []
            for inner_train, inner_test in inner:
                try:
                    prediction, _, _, _, _ = fit_predict(train[inner_train], train[inner_test], options)
                    errors.append(np.mean(abs(prediction - y[train[inner_test]])))
                except RuntimeError as exc:
                    sensitivity.append({
                        "fold": fold,
                        "candidate": i,
                        "inner_mae": np.nan,
                        "failure": str(exc)
                    })
                    break
            loss = np.mean(errors) if len(errors) == len(inner) else np.inf
            losses.append(loss)
            if np.isfinite(loss):
                sensitivity.append({"fold": fold, "candidate": i, "inner_mae": loss, "failure": ""})

        if not np.isfinite(losses).any():
            raise RuntimeError(f"No convergent inner fit in fold {fold}.")
        choice = int(np.argmin(losses))
        prediction, model, fit_time, predict_time, target = fit_predict(train, test, candidates[choice])
        pred[test] = prediction

        selected = matched_training_rows(train, max_train, seed)
        mean_pred[test] = y[selected].mean()
        train_indices.append(selected.tolist())
        rows.append({
            "fold": fold,
            "candidate": choice,
            "train_n": len(selected),
            "test_n": len(test),
            "inner_mae": losses[choice],
            "mae": np.mean(abs(prediction - y[test])),
            "fit_seconds": fit_time,
            "prediction_seconds": predict_time
        })
        solvers.extend({"fold": fold, **row} for row in diagnostics(model, target))
    return {
        "prediction": pred,
        "mean_prediction": mean_pred,
        "folds": folds,
        "train_indices": train_indices,
        "metrics": extended_regression(y, pred, target_units="kg"),
        "timing": pd.DataFrame(rows),
        "solvers": pd.DataFrame(solvers),
        "sensitivity": pd.DataFrame(sensitivity)
    }


def regression_reference(X, y, weights, results, seed=42, max_train=256):
    """Match regression objectives on the first outer test fold."""
    grids = regression_grid()
    rows = []
    for name, result in results.items():
        train, test = result["folds"][0]
        train = matched_training_rows(train, max_train, seed)
        parameters = grids[name][int(result["timing"].iloc[0].candidate)]
        scaler = fit_scaler(X[train])
        X_train = transform(X[train], scaler)
        X_test = transform(X[test], scaler)
        mean, sd = y[train].mean(), y[train].std()
        target = (y[train] - mean) / sd
        sample_weights = weights[train] / weights[train].mean()
        model, mapper = fit_regressor(X_train, target, parameters, seed, sample_weights)
        if mapper is not None:
            X_train = mapper.transform(X_train)
            X_test = mapper.transform(X_test)
        family = parameters["family"]
        kernel = parameters.get("kernel", "linear")
        C = parameters["C"]

        if family in ("epsilon", "weighted", "nu"):
            params = {
                "C": C,
                "kernel": kernel if kernel != "polynomial" else "poly",
                "tol": 1e-8,
                "gamma": 1.0 if kernel == "polynomial" else 1 / (2 * REGRESSION_SIGMA ** 2),
                "coef0": 1.0,
                "degree": 2
            }
            if family == "nu":
                ref = NuSVR(nu=parameters["nu"], **params).fit(X_train, target)
            else:
                ref = SVR(epsilon=parameters["epsilon"], **params).fit(
                    X_train, target, sample_weight=sample_weights if family == "weighted" else None)
            reference_prediction = ref.predict(X_test)
        elif family == "ls" and kernel == "linear":
            reference_prediction = Ridge(alpha=1 / C).fit(X_train, target).predict(X_test)
        elif family == "ls":
            K = kernel_matrix(X_train, X_train, "rbf", REGRESSION_SIGMA, None)
            center = KernelCenterer().fit(K)
            Kt = kernel_matrix(X_test, X_train, "rbf", REGRESSION_SIGMA, None)
            ref = KernelRidge(alpha=1 / C, kernel="precomputed")
            ref.fit(center.transform(K), target - target.mean())
            reference_prediction = ref.predict(center.transform(Kt)) + target.mean()
        elif parameters["loss"] == "epsilon":
            ref = SVR(C=C, kernel="linear", epsilon=parameters["epsilon"], tol=1e-8)
            reference_prediction = ref.fit(X_train, target).predict(X_test)
        else:
            design = np.column_stack((X_train, np.ones(len(X_train))))
            epsilon = parameters["epsilon"]

            def objective(theta):
                residual = target - design @ theta
                excess = np.maximum(abs(residual) - epsilon, 0.0)
                w = theta.copy()
                w[-1] = 0.0
                return 0.5 * (w @ w) + C * (excess @ excess), w - 2 * C * design.T @ (excess * np.sign(residual))

            ref = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                           options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 10000})
            if not ref.success:
                raise RuntimeError(ref.message)
            reference_prediction = X_test @ ref.x[:-1] + ref.x[-1]

        difference = sd * (np.asarray(model.predict(X_test)) - reference_prediction)
        rows.append({
            "model": name,
            "max_abs_difference": np.max(abs(difference)),
            "prediction_rmse": np.sqrt(np.mean(difference ** 2)),
            "reference_mae": np.mean(abs(mean + sd * reference_prediction - y[test]))
        })
    return pd.DataFrame(rows)


def regression_intervals(X, y, groups, result, seed=42, max_train=256):
    """Estimate residual intervals from separate training-group predictions."""
    grids = regression_grid()["Epsilon-SVR rbf"]
    lo = np.empty(len(y))
    hi = np.empty(len(y))
    for fold, (train, test) in enumerate(result["folds"]):
        split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + fold)
        proper_index, calibration_index = next(split.split(X[train], y[train], groups[train]))
        proper = train[proper_index]
        calibration = train[calibration_index]
        # choose the penalty on proper-training groups only
        losses = []
        for parameters in grids:
            errors = []
            for i, j in GroupKFold(3).split(X[proper], y[proper], groups[proper]):
                fit_rows = matched_training_rows(proper[i], max_train, seed)
                validation_rows = proper[j]
                scaler = fit_scaler(X[fit_rows])
                mean, sd = y[fit_rows].mean(), y[fit_rows].std()
                X_train = transform(X[fit_rows], scaler)
                target = (y[fit_rows] - mean) / sd
                model, mapper = fit_regressor(X_train, target, parameters, seed)
                pred = mean + sd * regression_predict(model, mapper, transform(X[validation_rows], scaler))
                errors.append(np.mean(abs(y[validation_rows] - pred)))
            losses.append(np.mean(errors))

        fit_rows = matched_training_rows(proper, max_train, seed)
        scaler = fit_scaler(X[fit_rows])
        mean, sd = y[fit_rows].mean(), y[fit_rows].std()
        model, mapper = fit_regressor(transform(X[fit_rows], scaler), (y[fit_rows] - mean) / sd,
                                 grids[int(np.argmin(losses))], seed)
        cal_pred = mean + sd * regression_predict(model, mapper, transform(X[calibration], scaler))
        test_pred = mean + sd * regression_predict(model, mapper, transform(X[test], scaler))
        radius = np.quantile(abs(y[calibration] - cal_pred), 0.9, method="higher")
        lo[test] = test_pred - radius
        hi[test] = test_pred + radius
    return lo, hi


def scaling_experiment(X, y, result, seed=42):
    """Compare feature-space models as training size increases on one fold."""
    train, test = result["folds"][0]
    order = np.random.default_rng(seed).permutation(train)
    rows = []
    for n in (256, 1024, 4096, len(train)):
        fit_rows = order[:n]
        scaler = fit_scaler(X[fit_rows])
        mean, sd = y[fit_rows].mean(), y[fit_rows].std()
        X_train = transform(X[fit_rows], scaler)
        X_test = transform(X[test], scaler)
        C = 0.5 * 256 / n
        models = {
            "LS-SVM linear": {"family": "ls", "kernel": "linear", "C": C},
            "Primal squared epsilon": {"family": "primal", "loss": "squared_epsilon",
                                      "epsilon": 0.05, "C": C},
            "Nystrom SVR": {"family": "primal", "loss": "epsilon", "C": C,
                            "epsilon": 0.05, "features": ("nystrom", 64)},
            "Fourier SVR": {"family": "primal", "loss": "epsilon", "C": C,
                            "epsilon": 0.05, "features": ("fourier", 64)},
        }
        for name, parameters in models.items():
            start = perf_counter()
            model, mapper = fit_regressor(X_train, (y[fit_rows] - mean) / sd, parameters, seed)
            elapsed = perf_counter() - start
            pred = mean + sd * regression_predict(model, mapper, X_test)
            width = 64 if mapper is not None else X_train.shape[1]
            rows.append({
                "model": name,
                "n": len(fit_rows),
                "mae": np.mean(abs(y[test] - pred)),
                "fit_seconds": elapsed,
                "feature_mib": len(fit_rows) * width * 8 / 2 ** 20,
                "gram_mib": len(fit_rows) ** 2 * 8 / 2 ** 20
            })
    return pd.DataFrame(rows)


def regression_feature_analysis(X, y, result, names, seed=42, max_train=256):
    """Permutation, deletion, and marginal response of a Gaussian SVR."""
    rng = np.random.default_rng(seed)
    grid = regression_grid()["Epsilon-SVR rbf"]
    rows = []
    curves = []
    points = np.linspace(0.1, 0.9, 9)
    for fold, (train, test) in enumerate(result["folds"]):
        fit_rows = matched_training_rows(train, max_train, seed)
        parameters = grid[int(result["timing"].iloc[fold].candidate)]
        scaler = fit_scaler(X[fit_rows])
        X_train = transform(X[fit_rows], scaler)
        X_test = transform(X[test], scaler)
        mean, sd = y[fit_rows].mean(), y[fit_rows].std()
        target = (y[fit_rows] - mean) / sd
        model, mapper = fit_regressor(X_train, target, parameters, seed)
        base = np.mean(abs(y[test] - (mean + sd * regression_predict(model, mapper, X_test))))
        for j, name in enumerate(names):
            errors = []
            for _ in range(3):
                perturbed = replace_feature(X_test, j, rng.permutation(X_test[:, j]))
                errors.append(np.mean(abs(y[test] - (mean + sd * regression_predict(model, mapper, perturbed)))))
            keep = np.arange(X.shape[1]) != j
            reduced, reduced_mapper = fit_regressor(X_train[:, keep], target, parameters, seed)
            deletion = np.mean(abs(y[test] - (mean + sd * regression_predict(reduced, reduced_mapper, X_test[:, keep]))))
            rows.append({
                "fold": fold,
                "feature": name,
                "permutation_delta_mae": np.mean(errors) - base,
                "deletion_delta_mae": deletion - base
            })
        j = names.index("BMXWAIST")
        for value in np.quantile(X[fit_rows, j], points):
            perturbed = replace_feature(X[test], j, value)
            fitted = mean + sd * regression_predict(model, mapper, transform(perturbed, scaler))
            curves.append({"fold": fold, "waist_cm": value, "predicted_kg": fitted.mean()})
    return pd.DataFrame(rows), pd.DataFrame(curves)


def regression_permutation_importance(X, y, weights, timing, folds, names, seed=42, max_train=256):
    rows = []
    grids = regression_grid()
    for fold, (train, test) in enumerate(folds):
        fit_rows = matched_training_rows(train, max_train, seed)
        scaler = fit_scaler(X[fit_rows])
        X_train = transform(X[fit_rows], scaler)
        X_test = transform(X[test], scaler)
        mean, sd = y[fit_rows].mean(), y[fit_rows].std()
        target = (y[fit_rows] - mean) / sd
        sample_weights = weights[fit_rows] / weights[fit_rows].mean()
        rng = np.random.default_rng(seed + fold)
        permutations = [rng.permutation(len(test)) for _ in names]
        for name, candidates in grids.items():
            choice = timing.loc[(timing.model == name) & (timing.fold == fold), "candidate"].iloc[0]
            parameters = candidates[int(choice)]
            model, mapper = fit_regressor(X_train, target, parameters, seed, sample_weights)
            pred = mean + sd * regression_predict(model, mapper, X_test)
            base = np.mean(abs(pred - y[test]))
            for j, feature in enumerate(names):
                permuted = replace_feature(X_test, j, X_test[permutations[j], j])
                pred = mean + sd * regression_predict(model, mapper, permuted)
                rows.append({
                    "model": name,
                    "fold": fold,
                    "feature": feature,
                    "delta_mae": np.mean(abs(pred - y[test])) - base
                })
    return {"permutation": rows}
