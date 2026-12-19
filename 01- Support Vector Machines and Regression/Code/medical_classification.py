"""Nested classification, calibration, and feature analysis for Dermatology."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import (f1_score, balanced_accuracy_score, log_loss,
                             roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.svm import SVC, NuSVC as ReferenceNuSVC

from direct_multiclass_svm import CrammerSingerSVM, WeightedSVM
from kernel_approximation import NystromFeatures, RandomFourierFeatures
from kernels import kernel_matrix
from medical_data import fit_scaler, transform, replace_feature
from medical_diagnostics import diagnostics
from nu_svm import NuSVC
from one_class_svm import OneClassSVM
from primal_svm import PrimalSVM, LeastSquaresSVM
from probabilistic_svm import PlattScaling, IsotonicCalibration, pairwise_coupling, sigmoid
from report_evaluation import extended_classification, binary_score_curve
from svm import BinarySVM


FEATURE_SUBSETS = {
    "Clinical and age": np.r_[0:11, 33],
    "Histopathology": np.arange(11, 33),
}


def class_weights(y):
    labels, counts = np.unique(y, return_counts=True)
    return dict(zip(labels, len(y) / (len(labels) * counts)))


def asymmetric_cost(y, classes):
    counts = np.array([(y == c).sum() for c in classes])
    cost = 1.0 - np.eye(len(classes))
    # an illustrative penalty for a rare-to-common error
    cost[counts.argmin(), counts.argmax()] = 3.0
    return cost


def ovo_scores(pair_scores, pairs, n_classes):
    votes = np.zeros((len(pair_scores), n_classes))
    margins = np.zeros_like(votes)
    for (i, j), score in zip(pairs, pair_scores.T):
        votes[:, i] += score < 0
        votes[:, j] += score >= 0
        margins[:, i] -= score
        margins[:, j] += score
    return votes + margins / (3 * (1 + abs(margins)))


class MulticlassMargins:
    """Binary margin models combined by votes or one-vs-rest scores."""

    def __init__(self, family, strategy, C=0.1, kernel="linear", sigma=5.0,
                 nu_fraction=0.5, loss="hinge", features=None, seed=42):
        self.family = family
        self.strategy = strategy
        self.C = C
        self.kernel = kernel
        self.sigma = sigma
        self.nu_fraction = nu_fraction
        self.loss = loss
        self.features = features
        self.seed = seed

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.mapper_ = None
        self.scale_ = np.sqrt(X.shape[1]) if self.kernel == "polynomial" else 1.0
        X = X / self.scale_
        if self.features is not None:
            kind, rank = self.features
            mapper = NystromFeatures if kind == "nystrom" else RandomFourierFeatures
            self.mapper_ = mapper(min(rank, len(X)), self.sigma, self.seed).fit(X)
            X = self.mapper_.transform(X)
        self.models_ = []
        weights = class_weights(y)
        pairs = combinations(self.classes_, 2) if self.strategy == "ovo" else ((None, c) for c in self.classes_)
        for a, b in pairs:
            keep = np.ones(len(y), dtype=bool) if a is None else (y == a) | (y == b)
            X_pair = X[keep]
            target = (y[keep] == b).astype(int)
            if self.family == "c":
                model = WeightedSVM(C=self.C, kernel=self.kernel, sigma=self.sigma, tol=1e-5).fit(X_pair, target)
            elif self.family == "weighted":
                model = WeightedSVM(C=self.C, kernel=self.kernel, sigma=self.sigma, tol=1e-5).fit(
                    X_pair, target, sample_weight=np.array([weights[c] for c in y[keep]]))
            elif self.family == "nu":
                nu = self.nu_fraction * 2 * min(target.sum(), len(target) - target.sum()) / len(target)
                model = NuSVC(nu=nu, kernel=self.kernel, sigma=self.sigma, tol=1e-7).fit(X_pair, target)
            elif self.family == "primal":
                model = PrimalSVM(C=self.C, loss=self.loss, tol=1e-5).fit(X_pair, target)
            elif self.family == "ls":
                model = LeastSquaresSVM(C=self.C, kernel=self.kernel, sigma=self.sigma).fit(X_pair, 2 * target - 1)
            else:
                raise ValueError("Unknown binary model family.")

            self.models_.append((a, b, model))
        return self

    def pair_scores(self, X):
        X = X / self.scale_
        if self.mapper_ is not None:
            X = self.mapper_.transform(X)
        columns = []
        for _, _, model in self.models_:
            if isinstance(model, LeastSquaresSVM):
                margin = model.predict(X)
            else:
                margin = np.asarray(model.decision_function(X))
            if isinstance(model, NuSVC):
                if model.rho_ <= 1e-12:
                    raise RuntimeError("Nu-SVC has a zero margin scale.")
                margin = margin / model.rho_
            columns.append(margin)
        return np.column_stack(columns)

    def decision_function(self, X):
        pair = self.pair_scores(X)
        if self.strategy == "ovr":
            return pair
        pairs = [np.searchsorted(self.classes_, [a, b]) for a, b, _ in self.models_]
        return ovo_scores(pair, pairs, len(self.classes_))

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


def classification_grid():
    grids = {}
    penalties = (0.1, 0.5)
    for kernel in ("linear", "polynomial", "rbf"):
        for strategy in ("ovo", "ovr"):
            grids[f"C-SVC {kernel} {strategy}"] = [
                {"family": "c", "strategy": strategy, "kernel": kernel, "C": C}
                for C in penalties
            ]
    for strategy in ("ovo", "ovr"):
        grids[f"Nu-SVC RBF {strategy}"] = [
            {"family": "nu", "strategy": strategy, "kernel": "rbf", "nu_fraction": fraction}
            for fraction in (0.25, 0.75)
        ]
    for loss in ("hinge", "squared_hinge"):
        grids[f"Primal {loss} OVR"] = [
            {"family": "primal", "strategy": "ovr", "loss": loss, "C": C}
            for C in penalties
        ]
    for kernel in ("linear", "rbf"):
        grids[f"LS-SVM {kernel} OVR"] = [
            {"family": "ls", "strategy": "ovr", "kernel": kernel, "C": C}
            for C in penalties
        ]
    grids["Weighted RBF OVO"] = [
        {"family": "weighted", "strategy": "ovo", "kernel": "rbf", "C": C}
        for C in penalties
    ]
    for cost in ("uniform", "balanced", "asymmetric"):
        grids[f"Crammer-Singer {cost}"] = [
            {"family": "joint", "C": C, "cost": cost} for C in penalties
        ]
    for name, kind in (("Nystrom", "nystrom"), ("Fourier", "fourier")):
        grids[f"{name} SVC OVR"] = [
            {"family": "primal", "strategy": "ovr", "C": C, "features": (kind, rank)}
            for C, rank in ((0.1, 32), (0.5, 64))
        ]
    return grids


def fit_classifier(X, y, parameters, seed):
    options = dict(parameters)
    if options["family"] == "joint":
        model = CrammerSingerSVM(C=options["C"], tol=1e-5)
        cost = options["cost"]
        return model.fit(X, y, class_weight=class_weights(y) if cost == "balanced" else None,
                         cost=asymmetric_cost(y, np.unique(y)) if cost == "asymmetric" else None)
    return MulticlassMargins(seed=seed, **options).fit(X, y)


def classification_report(y, pred, scores, classes):
    result = extended_classification(y.tolist(), pred.tolist(), classes.tolist(), confidence=False)
    result.pop("roc_note", None)
    if result["multiclass_mcc"] is None:
        result["multiclass_mcc"] = 0.0
    for j, c in enumerate(classes):
        curve = binary_score_curve(y == c, scores[:, j])
        result["per_class"][str(c)]["roc_auc"] = curve["roc_auc"]
        result["per_class"][str(c)]["average_precision"] = curve["average_precision"]
    result["macro_roc_auc"] = np.mean([r["roc_auc"] for r in result["per_class"].values()])
    result["macro_average_precision"] = np.mean([r["average_precision"] for r in result["per_class"].values()])
    return result


def select_classifier(X, y, splits, candidates, seed):
    records = []
    for options in candidates:
        scores = []
        for train, val in splits:
            scaler = fit_scaler(X[train])
            model = fit_classifier(transform(X[train], scaler), y[train], options, seed)
            pred = model.predict(transform(X[val], scaler))
            scores.append(f1_score(y[val], pred, average="macro", zero_division=0))
        records.append(float(np.mean(scores)))
    return candidates[int(np.argmax(records))], records


def classification_cv(X, y, seed=42, grids=None):
    """Five outer folds, with model selection in three inner folds."""
    if grids is None:
        grids = classification_grid()
    classes = np.unique(y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    predictions = {}
    scores = {}
    selections = []
    solvers = []
    times = []
    costs = np.zeros(len(y))
    for name in ["Majority", *grids]:
        predictions[name] = np.empty_like(y)
        scores[name] = np.zeros((len(y), len(classes)))

    for fold, (train, test) in enumerate(folds):
        X_train = X[train]
        y_train = y[train]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=seed + fold).split(X_train, y_train))
        scaler = fit_scaler(X_train)
        X_fit = transform(X_train, scaler)
        X_test = transform(X[test], scaler)
        counts = np.array([(y_train == c).sum() for c in classes])
        predictions["Majority"][test] = classes[counts.argmax()]
        scores["Majority"][test] = counts / counts.sum()
        cost = asymmetric_cost(y_train, classes)

        for name, candidates in grids.items():
            start = perf_counter()
            options, inner_scores = select_classifier(X_train, y_train, inner, candidates, seed)
            elapsed = perf_counter() - start
            start = perf_counter()
            model = fit_classifier(X_fit, y_train, options, seed)
            fit_time = perf_counter() - start

            start = perf_counter()
            test_scores = model.decision_function(X_test)
            pred = classes[test_scores.argmax(axis=1)]
            prediction_time = perf_counter() - start

            predictions[name][test] = pred
            scores[name][test] = test_scores
            selections.append({
                "model": name,
                "fold": fold,
                "parameters": options,
                "inner_macro_f1": max(inner_scores)
            })
            for row in diagnostics(model, y_train):
                solvers.append({"model": name, "fold": fold, **row})
            times.append({
                "model": name,
                "fold": fold,
                "selection_seconds": elapsed,
                "fit_seconds": fit_time,
                "prediction_seconds": prediction_time,
                "mean_cost": cost[np.searchsorted(classes, y[test]), np.searchsorted(classes, pred)].mean(),
                "macro_f1": f1_score(y[test], pred, average="macro", zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y[test], pred)
            })
        true_index = np.searchsorted(classes, y[test])
        majority_index = np.searchsorted(classes, predictions["Majority"][test])
        costs[test] = cost[true_index, majority_index]

    reports = {name: classification_report(y, pred, scores[name], classes)
               for name, pred in predictions.items()}
    return {
        "reports": reports,
        "predictions": predictions,
        "scores": scores,
        "folds": folds,
        "selections": pd.DataFrame(selections),
        "solvers": pd.DataFrame(solvers),
        "times": pd.DataFrame(times),
        "majority_cost": costs.mean()
    }


def calibrate_pairs(model, X, y, X_test, method):
    scores = model.pair_scores(X)
    test_scores = model.pair_scores(X_test)
    k = len(model.classes_)
    pair_probabilities = np.zeros((len(X_test), k, k))
    for j, (a, b, _) in enumerate(model.models_):
        left, right = np.searchsorted(model.classes_, [a, b])
        keep = (y == a) | (y == b)
        if method == "sigmoid":
            probability = sigmoid(test_scores[:, j])
        else:
            estimator = PlattScaling() if method == "platt" else IsotonicCalibration()
            probability = estimator.fit(scores[keep, j], (y[keep] == b).astype(int)).predict(test_scores[:, j])
        pair_probabilities[:, left, right] = 1 - probability
        pair_probabilities[:, right, left] = probability
    return np.array([pairwise_coupling(row) for row in pair_probabilities])


def calibration_cv(X, y, folds, seed=42):
    classes = np.unique(y)
    methods = ("prevalence", "sigmoid", "platt", "isotonic")
    probabilities = {name: np.zeros((len(y), len(classes))) for name in methods}
    base_pred = np.empty_like(y)
    candidates = classification_grid()["C-SVC rbf ovo"]
    for fold, (train, test) in enumerate(folds):
        split = StratifiedShuffleSplit(1, test_size=0.25, random_state=seed + fold)
        fit_rows, calibration_rows = next(split.split(X[train], y[train]))
        fit_rows = train[fit_rows]
        calibration_rows = train[calibration_rows]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=seed + fold).split(X[fit_rows], y[fit_rows]))
        options, _ = select_classifier(X[fit_rows], y[fit_rows], inner, candidates, seed)
        scaler = fit_scaler(X[fit_rows])
        model = fit_classifier(transform(X[fit_rows], scaler), y[fit_rows], options, seed)
        X_calibration = transform(X[calibration_rows], scaler)
        X_test = transform(X[test], scaler)
        base_pred[test] = model.predict(X_test)
        probabilities["prevalence"][test] = np.array([(y[fit_rows] == c).mean() for c in classes])
        for method in ("sigmoid", "platt", "isotonic"):
            probabilities[method][test] = calibrate_pairs(
                model, X_calibration, y[calibration_rows], X_test, method
            )

    one_hot = y[:, None] == classes
    reports = []
    for name, probability in probabilities.items():
        reports.append({
            "method": name,
            "log_loss": log_loss(y, probability, labels=classes),
            "brier": np.mean(np.sum((probability - one_hot) ** 2, axis=1)),
            "accuracy": np.mean(classes[probability.argmax(axis=1)] == y),
            "macro_roc_auc": roc_auc_score(one_hot, probability, average="macro"),
            "macro_average_precision": average_precision_score(one_hot, probability, average="macro")
        })
    return pd.DataFrame(reports), probabilities, base_pred


def novelty_cv(X, y, folds, seed=42):
    """Withhold each diagnosis from the reference population in turn."""
    rows = []
    for unknown in np.unique(y):
        for fold, (train, test) in enumerate(folds):
            known = train[y[train] != unknown]
            scaler = fit_scaler(X[known])
            X_reference = transform(X[known], scaler)
            X_test = transform(X[test], scaler)
            model = OneClassSVM(nu=0.1, sigma=5.0, tol=1e-7).fit(X_reference)
            score = -model.decision_function(X_test)
            actual = y[test] == unknown
            alarm = score > 0
            curve = binary_score_curve(actual, score)
            rows.append({
                "unknown": unknown,
                "fold": fold,
                "auroc": curve["roc_auc"],
                "ap": curve["average_precision"],
                "detection": alarm[actual].mean(),
                "false_alarm": alarm[~actual].mean(),
                "support_fraction": len(model.support_indices_) / len(X_reference),
                "kkt": model.kkt_violation_
            })
    return pd.DataFrame(rows)


def hard_margin_feasibility(X, y, folds):
    rows = []
    for fold, (train, _) in enumerate(folds):
        X_train = transform(X[train], fit_scaler(X[train]))
        for a, b in combinations(np.unique(y), 2):
            keep = (y[train] == a) | (y[train] == b)
            signed_labels = np.where(y[train][keep] == b, 1.0, -1.0)
            constraints = signed_labels[:, None] * np.column_stack((X_train[keep], np.ones(keep.sum())))
            result = linprog(np.zeros(constraints.shape[1]), A_ub=-constraints, b_ub=-np.ones(len(constraints)),
                             bounds=(None, None), method="highs")
            rows.append({
                "fold": fold,
                "class_a": a,
                "class_b": b,
                "feasible": result.success,
                "status": result.status
            })
    return pd.DataFrame(rows)


def paired_macro_f1(y, predictions, baseline, seed=42, n_boot=2000):
    """Paired intervals conditional on the saved cross-fitted predictions."""
    rng = np.random.default_rng(seed)
    classes, label = np.unique(y, return_inverse=True)
    k = len(classes)
    groups = [np.flatnonzero(label == j) for j in range(k)]
    draws = np.column_stack([rng.choice(g, size=(n_boot, len(g)), replace=True) for g in groups])

    def scores(pred):
        code = k * label + np.searchsorted(classes, pred)
        result = []
        for draw in draws:
            confusion = np.bincount(code[draw], minlength=k * k).reshape(k, k)
            result.append(np.mean(2 * confusion.diagonal() / (confusion.sum(axis=0) + confusion.sum(axis=1))))
        return np.asarray(result)

    base = scores(predictions[baseline])
    rows = []
    for name, pred in predictions.items():
        model_scores = scores(pred)
        difference = model_scores - base
        low, high = np.quantile(difference, [0.025, 0.975])
        rows.append({
            "model": name,
            "delta": f1_score(y, pred, average="macro") - f1_score(y, predictions[baseline], average="macro"),
            "lower": low,
            "upper": high
        })
    return pd.DataFrame(rows)


def fold_ranking_metrics(y, scores, folds):
    classes = np.unique(y)
    rows = []
    for name, model_scores in scores.items():
        for fold, (_, test) in enumerate(folds):
            one_hot = y[test, None] == classes
            rows.append({
                "model": name,
                "fold": fold,
                "macro_auroc": roc_auc_score(one_hot, model_scores[test], average="macro"),
                "macro_ap": average_precision_score(one_hot, model_scores[test], average="macro")
            })
    return pd.DataFrame(rows)


def probability_reliability(y, probability, bins=10):
    """Top-label reliability and count-weighted calibration error."""
    classes = np.unique(y)
    confidence = np.max(probability, axis=1)
    correct = classes[np.argmax(probability, axis=1)] == y
    group = np.minimum((bins * confidence).astype(int), bins - 1)
    rows = []
    for j in range(bins):
        keep = group == j
        if keep.any():
            rows.append({
                "bin": j,
                "count": keep.sum(),
                "confidence": confidence[keep].mean(),
                "accuracy": correct[keep].mean()
            })
    df = pd.DataFrame(rows)
    ece = np.sum(df["count"] * abs(df["confidence"] - df["accuracy"])) / len(y)
    return df, float(ece)


def fit_hard_margin(X, y):
    classes = np.unique(y)
    models = []
    for i, j in combinations(range(len(classes)), 2):
        mask = (y == classes[i]) | (y == classes[j])
        model = BinarySVM(C=None, kernel="linear", tol=1e-3, max_passes=100)
        models.append((i, j, model.fit(X[mask], y[mask])))
    return classes, models


def hard_margin_scores(X, classes, models):
    pair_scores = np.column_stack([model.decision_function(X) for _, _, model in models])
    pairs = [(i, j) for i, j, _ in models]
    return ovo_scores(pair_scores, pairs, len(classes))


def hard_margin_cv(X, y, folds):
    """Linear hard-margin OVO on feasible training problems."""
    classes = np.unique(y)
    scores = np.zeros((len(y), len(classes)))
    rows = []
    for fold, (train, test) in enumerate(folds):
        scaler = fit_scaler(X[train])
        X_train = transform(X[train], scaler)
        X_test = transform(X[test], scaler)
        _, models = fit_hard_margin(X_train, y[train])
        scores[test] = hard_margin_scores(X_test, classes, models)
        for i, j, model in models:
            keep = (y[train] == classes[i]) | (y[train] == classes[j])
            rows.extend({"fold": fold, "class_a": classes[i], "class_b": classes[j], **row}
                        for row in diagnostics(model, y[train][keep]))
    pred = classes[scores.argmax(axis=1)]
    return classification_report(y, pred, scores, classes), pred, scores, pd.DataFrame(rows)


def reference_classification(X, y, results, seed=42):
    """Compare selected binary models with matched scikit-learn objectives."""
    train, test = results["folds"][0]
    scaler = fit_scaler(X[train])
    X_train = transform(X[train], scaler)
    X_test = transform(X[test], scaler)
    rows = []
    selected = results["selections"].loc[results["selections"]["fold"] == 0]
    for row in selected.itertuples():
        parameters = row.parameters
        if parameters["family"] == "joint":
            continue
        model = fit_classifier(X_train, y[train], parameters, seed)
        train_features = X_train / model.scale_
        test_features = X_test / model.scale_
        if model.mapper_ is not None:
            train_features = model.mapper_.transform(train_features)
            test_features = model.mapper_.transform(test_features)
        actual = model.pair_scores(X_test)

        for pair_index, (class_a, class_b, component) in enumerate(model.models_):
            if class_a is None:
                keep = np.ones(len(train), dtype=bool)
            else:
                keep = (y[train] == class_a) | (y[train] == class_b)
            pair_features = train_features[keep]
            target = (y[train][keep] == class_b).astype(int)
            signed = 2 * target - 1

            if isinstance(component, (WeightedSVM, NuSVC)):
                opts = {
                    "kernel": "poly" if component.kernel == "polynomial" else component.kernel,
                    "degree": 2,
                    "coef0": 1.0,
                    "gamma": 1 / (2 * component.sigma ** 2) if component.kernel == "rbf" else 1.0,
                    "tol": 1e-8
                }
                if isinstance(component, NuSVC):
                    ref = ReferenceNuSVC(nu=component.nu, **opts).fit(pair_features, target)
                else:
                    sample_weights = component.caps_ / component.C
                    ref = SVC(C=component.C, **opts).fit(pair_features, target,
                                                       sample_weight=sample_weights)
                reference_scores = ref.decision_function(test_features)
            elif isinstance(component, PrimalSVM) and component.loss == "hinge":
                ref = SVC(C=component.C, kernel="linear", tol=1e-8).fit(pair_features, target)
                reference_scores = ref.decision_function(test_features)
            elif isinstance(component, PrimalSVM):
                def objective(theta):
                    residual = np.maximum(1 - signed * (pair_features @ theta[:-1] + theta[-1]), 0.0)
                    grad = -2 * component.C * signed * residual
                    return (0.5 * theta[:-1] @ theta[:-1] + component.C * residual @ residual,
                            np.r_[theta[:-1] + pair_features.T @ grad, grad.sum()])
                ref = minimize(objective, np.zeros(pair_features.shape[1] + 1), jac=True, method="L-BFGS-B",
                               options={"gtol": 1e-9, "ftol": 1e-14, "maxiter": 5000})
                if not ref.success:
                    raise RuntimeError(ref.message)
                reference_scores = test_features @ ref.x[:-1] + ref.x[-1]
            elif isinstance(component, LeastSquaresSVM) and component.kernel == "linear":
                reference_scores = Ridge(alpha=1 / component.C).fit(pair_features, signed).predict(test_features)
            else:
                K = kernel_matrix(pair_features, pair_features, component.kernel, component.sigma, component.degree)
                system = np.ones((len(pair_features) + 1, len(pair_features) + 1))
                system[:-1, :-1] = K + np.eye(len(pair_features)) / component.C
                system[-1, -1] = 0.0
                beta = np.linalg.solve(system, np.r_[signed, 0.0])
                K_test = kernel_matrix(test_features, pair_features, component.kernel,
                                       component.sigma, component.degree)
                reference_scores = K_test @ beta[:-1] + beta[-1]

            error = actual[:, pair_index] - reference_scores
            rows.append({
                "model": row.model,
                "pair": pair_index,
                "max_abs_score_error": np.max(abs(error)),
                "rmse_score": np.sqrt(np.mean(error ** 2)),
                "sign_agreement": np.mean((actual[:, pair_index] >= 0) == (reference_scores >= 0))
            })
    return pd.DataFrame(rows)


def classification_feature_analysis(X, y, cv, seed=42):
    """Measure held-out macro-F1 changes for clinical and histological features."""
    rng = np.random.default_rng(seed)
    name = "C-SVC rbf ovo"
    records = []
    selections = cv["selections"].loc[cv["selections"].model == name]
    for fold, (train, test) in enumerate(cv["folds"]):
        parameters = selections.loc[selections.fold == fold, "parameters"].iloc[0]
        scaler = fit_scaler(X[train])
        X_train = transform(X[train], scaler)
        X_test = transform(X[test], scaler)
        model = fit_classifier(X_train, y[train], parameters, seed)
        base = f1_score(y[test], model.predict(X_test), average="macro", zero_division=0)
        for j in range(X.shape[1]):
            scores = []
            for _ in range(3):
                permuted = replace_feature(X_test, j, rng.permutation(X_test[:, j]))
                scores.append(f1_score(y[test], model.predict(permuted), average="macro", zero_division=0))
            records.append({
                "fold": fold,
                "feature": j + 1,
                "delta_macro_f1": base - np.mean(scores)
            })
    return pd.DataFrame(records)


def predict_feature_subset(X, y, train, test, columns, parameters, seed):
    scaler = fit_scaler(X[train][:, columns])
    X_train = transform(X[train][:, columns], scaler)
    X_test = transform(X[test][:, columns], scaler)
    model = fit_classifier(X_train, y[train], parameters, seed)
    return model.predict(X_test)


def classification_ablation(X, y, cv, seed=42):
    """Refit the Gaussian OVO model using clinical or histological predictors."""
    selections = cv["selections"].loc[cv["selections"].model == "C-SVC rbf ovo"]
    rows = []
    for name, columns in FEATURE_SUBSETS.items():
        pred = np.empty_like(y)
        for fold, (train, test) in enumerate(cv["folds"]):
            parameters = selections.loc[selections.fold == fold, "parameters"].iloc[0]
            pred[test] = predict_feature_subset(X, y, train, test, columns, parameters, seed)
        rows.append({
            "features": name,
            "count": len(columns),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred)
        })
    return pd.DataFrame(rows)


def classification_permutation_importance(X, y, cv, seed=42):
    rows = []
    selections = cv["selections"]
    for fold, (train, test) in enumerate(cv["folds"]):
        scaler = fit_scaler(X[train])
        X_train = transform(X[train], scaler)
        X_test = transform(X[test], scaler)
        rng = np.random.default_rng(seed + fold)
        permutations = [rng.permutation(len(test)) for _ in range(X.shape[1])]
        for name in cv["predictions"]:
            if name == "Majority":
                continue
            if name == "Hard-margin linear OVO":
                classes, models = fit_hard_margin(X_train, y[train])

                def predict(X_eval):
                    return classes[hard_margin_scores(X_eval, classes, models).argmax(axis=1)]
            else:
                selected = selections[(selections.model == name) & (selections.fold == fold)]
                parameters = selected["parameters"].iloc[0]
                model = fit_classifier(X_train, y[train], parameters, seed)
                predict = model.predict
            pred = predict(X_test)
            base = f1_score(y[test], pred, average="macro", zero_division=0)
            for j, permutation in enumerate(permutations):
                permuted = replace_feature(X_test, j, X_test[permutation, j])
                score = f1_score(y[test], predict(permuted), average="macro", zero_division=0)
                rows.append({
                    "model": name,
                    "fold": fold,
                    "feature": j + 1,
                    "delta_macro_f1": base - score
                })
    return {"permutation": rows}


def classification_sensitivity(X, y, cv, seed=42):
    rows = []
    ablation = []
    grids = classification_grid()
    for fold, (train, test) in enumerate(cv["folds"]):
        inner = list(StratifiedKFold(3, shuffle=True, random_state=seed + fold).split(X[train], y[train]))
        for name, candidates in grids.items():
            selected, values = select_classifier(X[train], y[train], inner, candidates, seed)
            for i, value in enumerate(values):
                rows.append({"model": name, "fold": fold, "candidate": i, "macro_f1": value})
            for subset, columns in FEATURE_SUBSETS.items():
                pred = predict_feature_subset(X, y, train, test, columns, selected, seed)
                score = f1_score(y[test], pred, average="macro", zero_division=0)
                ablation.append({"model": name, "fold": fold, "subset": subset, "macro_f1": score})
    return {"sensitivity": rows, "ablation": ablation}
