"""Binary SVM trained by sequential minimal optimization (SMO)."""

from math import inf, isfinite
from numbers import Real

from kernels import gram_matrix, kernel_value


class BinarySVM:
    """Fit a linear or kernel SVM from its box-constrained dual."""

    def __init__(
        self,
        C=1.0,
        kernel="linear",
        degree=2,
        sigma=1.0,
        tol=1e-3,
        alpha_tol=1e-7,
        max_passes=20,
        max_iter=30000,
    ):
        if C is not None and (not isfinite(C) or C <= 0):
            raise ValueError("C must be positive or None for hard margin.")
        if (not isfinite(tol) or not isfinite(alpha_tol)
                or tol <= 0 or alpha_tol <= 0 or max_passes < 1 or max_iter < 1):
            raise ValueError("Invalid tolerance or iteration budget.")

        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.sigma = sigma
        self.tol = tol
        self.alpha_tol = alpha_tol
        self.max_passes = max_passes
        self.max_iter = max_iter

    def fit(self, X, y):
        X = [tuple(map(float, row)) for row in X]
        if not X or len(X) != len(y) or not X[0]:
            raise ValueError("X and y must contain equal nonzero sample counts.")
        if any(len(row) != len(X[0]) for row in X):
            raise ValueError("Inconsistent feature dimension.")

        if not all(isfinite(value) for row in X for value in row):
            raise ValueError("Features must be finite.")

        if any(label is None or (isinstance(label, Real) and not isfinite(label))
               for label in y):
            raise ValueError("Labels must be finite.")
        classes = sorted(set(y))
        if len(classes) != 2:
            raise ValueError("Exactly two distinct classes required.")

        labels = [-1.0 if value == classes[0] else 1.0 for value in y]
        K = gram_matrix(X, self.kernel, degree=self.degree, sigma=self.sigma)
        n = len(X)
        alpha = [0.0] * n
        b = 0.0
        C = inf if self.C is None else self.C

        # Cache training scores to avoid recomputing a kernel sum at each step.
        scores = [0.0] * n
        passes = 0
        iterations = 0

        while passes < self.max_passes and iterations < self.max_iter:
            changes = 0
            for i in range(n):
                error_i = scores[i] - labels[i]
                violates_kkt = (
                    labels[i] * error_i < -self.tol
                    and alpha[i] < C - self.alpha_tol
                ) or (
                    labels[i] * error_i > self.tol
                    and alpha[i] > self.alpha_tol
                )
                if not violates_kkt:
                    continue

                candidates = sorted(
                    (j for j in range(n) if j != i),
                    key=lambda j: abs(error_i - (scores[j] - labels[j])),
                    reverse=True,
                )

                for j in candidates:
                    error_j = scores[j] - labels[j]
                    old_i, old_j = alpha[i], alpha[j]
                    same_label = labels[i] == labels[j]

                    if same_label:
                        lower = max(0.0, old_i + old_j - C)
                        upper = old_i + old_j
                        if C != inf:
                            upper = min(C, upper)
                    else:
                        lower = max(0.0, old_j - old_i)
                        upper = min(C, C + old_j - old_i) if C != inf else inf

                    if upper - lower <= self.alpha_tol:
                        continue

                    eta = K[i][i] + K[j][j] - 2.0 * K[i][j]
                    if eta <= 1e-12:
                        # Degenerate pairs have a linear objective on this interval.
                        slope = labels[j] * (error_i - error_j)
                        if abs(slope) <= 1e-12:
                            continue
                        new_j = upper if slope > 0 else lower
                        if not isfinite(new_j):
                            raise ValueError(
                                "Unbounded hard-margin dual; data may not be separable."
                            )
                    else:
                        unconstrained = old_j + labels[j] * (error_i - error_j) / eta
                        new_j = max(lower, min(upper, unconstrained))

                    change_j = new_j - old_j
                    if abs(change_j) < self.alpha_tol * (
                        1 + abs(new_j) + abs(old_j)
                    ):
                        continue

                    new_i = old_i + labels[i] * labels[j] * (old_j - new_j)
                    change_i = new_i - old_i
                    bias_i = (
                        -error_i
                        - labels[i] * change_i * K[i][i]
                        - labels[j] * change_j * K[i][j]
                    )
                    bias_j = (
                        -error_j
                        - labels[i] * change_i * K[i][j]
                        - labels[j] * change_j * K[j][j]
                    )

                    if self.alpha_tol < new_i < C - self.alpha_tol:
                        bias_change = bias_i
                    elif self.alpha_tol < new_j < C - self.alpha_tol:
                        bias_change = bias_j
                    else:
                        bias_change = 0.5 * (bias_i + bias_j)

                    alpha[i], alpha[j] = new_i, new_j
                    b += bias_change
                    for k in range(n):
                        scores[k] += (
                            labels[i] * change_i * K[i][k]
                            + labels[j] * change_j * K[j][k]
                            + bias_change
                        )
                    changes += 1
                    break

            iterations += 1
            passes = passes + 1 if changes == 0 else 0

        self.X_ = X
        self.y_ = labels
        self.classes_ = tuple(classes)
        self.alpha_ = alpha
        self.intercept_ = b
        self.support_indices_ = [
            i for i, coefficient in enumerate(alpha)
            if coefficient > self.alpha_tol
        ]
        self.n_iter_ = iterations
        self.training_scores_ = scores
        self.converged_ = (
            passes >= self.max_passes
            and iterations < self.max_iter
            and self.kkt_violation() <= max(5 * self.tol, 2 * self.alpha_tol)
        )
        self.dual_objective_ = (
            sum(alpha)
            - 0.5 * sum(
                alpha[i] * labels[i] * (scores[i] - b)
                for i in range(n)
            )
        )
        if not self.converged_:
            raise RuntimeError(
                f"SMO stopped after {iterations} iterations without meeting "
                f"the KKT tolerance (residual={self.kkt_violation():.4g})."
            )
        return self

    def decision_function(self, X):
        if not hasattr(self, "X_"):
            raise RuntimeError("Fit the model before predicting.")

        values = []
        for sample in X:
            if len(sample) != len(self.X_[0]):
                raise ValueError("Test feature dimension differs from training.")
            if not all(isfinite(v) for v in sample):
                raise ValueError("Features must be finite.")
            value = self.intercept_
            for i in self.support_indices_:
                value += self.alpha_[i] * self.y_[i] * kernel_value(
                    self.X_[i], sample, self.kernel,
                    degree=self.degree, sigma=self.sigma,
                )
            values.append(value)
        return values

    def predict(self, X):
        return [
            self.classes_[1] if score >= 0 else self.classes_[0]
            for score in self.decision_function(X)
        ]

    def slack_variables(self):
        """Return the optimal hinge slack for each training observation."""
        if not hasattr(self, "training_scores_"):
            raise RuntimeError("Fit the model before requesting slack variables.")
        return [
            max(0.0, 1.0 - label * score)
            for label, score in zip(self.y_, self.training_scores_)
        ]

    @property
    def support_vectors_(self):
        return [self.X_[i] for i in self.support_indices_]

    @property
    def coef_(self):
        if self.kernel != "linear":
            raise AttributeError("Input-space coefficients exist only for linear SVM.")
        return [
            sum(self.alpha_[i] * self.y_[i] * self.X_[i][feature]
                for i in self.support_indices_)
            for feature in range(len(self.X_[0]))
        ]

    def kkt_violation(self):
        if not hasattr(self, "X_"):
            raise RuntimeError("Fit the model before checking KKT conditions.")

        C = inf if self.C is None else self.C
        residuals = []
        for coefficient, label, score in zip(
            self.alpha_, self.y_, self.training_scores_
        ):
            margin = label * score
            if coefficient <= self.alpha_tol:
                residuals.append(max(0.0, 1.0 - margin))
            elif coefficient >= C - self.alpha_tol:
                residuals.append(max(0.0, margin - 1.0))
            else:
                residuals.append(abs(margin - 1.0))
        return max(residuals, default=0.0)
