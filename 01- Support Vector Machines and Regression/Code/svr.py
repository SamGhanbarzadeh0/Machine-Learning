"""Epsilon-insensitive SVR with a pairwise dual coordinate solver."""

from math import inf, isfinite

from kernels import gram_matrix, kernel_value


class EpsilonSVR:
    """Fit the two-multiplier SVR dual without a QP library."""

    def __init__(
        self,
        C=1.0,
        epsilon=0.1,
        kernel="rbf",
        degree=2,
        sigma=1.0,
        tol=1e-6,
        max_sweeps=400,
    ):
        if (not all(isfinite(value) for value in (C, epsilon, tol))
                or C <= 0 or epsilon < 0 or tol <= 0 or max_sweeps < 1):
            raise ValueError("Invalid SVR hyperparameters.")
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.degree = degree
        self.sigma = sigma
        self.tol = tol
        self.max_sweeps = max_sweeps

    def fit(self, X, y, sample_weight=None):
        X = [tuple(map(float, row)) for row in X]
        y = list(map(float, y))
        if not X or len(X) != len(y) or not X[0]:
            raise ValueError("X and y must contain equal nonzero sample counts.")
        if any(len(row) != len(X[0]) for row in X):
            raise ValueError("Inconsistent feature dimension.")

        n = len(X)
        if (not all(isfinite(value) for value in y)
                or not all(isfinite(value) for row in X for value in row)):
            raise ValueError("Input features and targets must be finite.")
        if sample_weight is None:
            weights = [1.0] * n
        else:
            weights = list(map(float, sample_weight))
            if (len(weights) != n or
                    any(not isfinite(w) or w <= 0 for w in weights)):
                raise ValueError("sample_weight must have one positive finite value per sample.")
        caps = [self.C * weight for weight in weights]
        if any(not isfinite(cap) for cap in caps):
            raise ValueError("Nonfinite weighted box constraints.")
        K = gram_matrix(X, self.kernel, degree=self.degree, sigma=self.sigma)
        beta = [0.0] * (2 * n)
        signs = [1.0] * n + [-1.0] * n
        linear = ([self.epsilon - value for value in y]
                  + [self.epsilon + value for value in y])
        scores = [0.0] * n

        # Gradient-based two-variable updates, following the SMO working-set
        # principle used for the epsilon-SVR dual in LIBSVM.  Only feasible
        # directions are considered, and the KKT gap is the stopping test.
        variable_caps = caps + caps
        diagonal = [K[i][i] for i in range(n)]
        max_updates = self.max_sweeps * (2 * n)
        stationarity_tol = max(self.tol, 1e-7)
        active_tol = 1e-12
        self.converged_ = False
        self.n_updates_ = 0

        for iteration in range(max_updates):
            # h_i = sign_i * gradient_i: equal for all free multipliers
            # at a solution, up to the multiplier of the equality constraint.
            scaled_gradients = [
                scores[i] + self.epsilon - y[i] for i in range(n)
            ] + [
                scores[i] - self.epsilon - y[i] for i in range(n)
            ]
            best_up = -1
            smallest_up = inf
            biggest_down = -inf
            for i in range(2 * n):
                if signs[i] > 0:
                    can_up = beta[i] < variable_caps[i] - active_tol
                    can_down = beta[i] > active_tol
                else:
                    can_up = beta[i] > active_tol
                    can_down = beta[i] < variable_caps[i] - active_tol
                value = scaled_gradients[i]
                if can_up and value < smallest_up:
                    smallest_up, best_up = value, i
                if can_down and value > biggest_down:
                    biggest_down = value
            self.working_set_gap_ = max(0.0, biggest_down - smallest_up)
            if self.working_set_gap_ <= stationarity_tol:
                self.converged_ = True
                break
            if best_up < 0:
                raise RuntimeError("No feasible SVR working set despite KKT violation.")

            i = best_up
            xi = i % n
            si = signs[i]
            room_i = variable_caps[i] - beta[i] if si > 0 else beta[i]
            best = None
            best_gain = -inf
            for j in range(2 * n):
                sj = signs[j]
                room_j = beta[j] if sj > 0 else variable_caps[j] - beta[j]
                maximum_step = min(room_i, room_j)
                if maximum_step <= active_tol:
                    continue
                slope = scaled_gradients[j] - smallest_up
                if slope <= 0.0:
                    continue
                xj = j % n
                curvature = max(0.0, diagonal[xi] + diagonal[xj] - 2 * K[xi][xj])
                step = min(maximum_step, slope / curvature) if curvature > 1e-14 else maximum_step
                gain = slope * step - 0.5 * curvature * step * step
                if gain > best_gain:
                    best_gain = gain
                    best = (j, step)
            if best is None:
                raise RuntimeError("SVR working-set selection stalled before KKT convergence.")
            j, step = best
            xj = j % n
            beta[i] += si * step
            beta[j] -= signs[j] * step
            for k in range(n):
                scores[k] += step * (K[xi][k] - K[xj][k])
            self.n_updates_ += 1
        else:
            raise RuntimeError(
                f"SVR working-set solver exceeded {max_updates} pair updates "
                f"(KKT gap={self.working_set_gap_:.6g})."
            )

        self.n_sweeps_ = 1 + self.n_updates_ // (2 * n)
        self.X_ = X
        self.y_ = y
        self.sample_weight_ = weights
        self.C_i_ = caps
        self.alpha_ = beta[:n]
        self.alpha_star_ = beta[n:]
        self.dual_coef_ = [
            self.alpha_[i] - self.alpha_star_[i] for i in range(n)
        ]
        self.support_indices_ = [
            i for i, coefficient in enumerate(self.dual_coef_)
            if abs(coefficient) > 1e-8
        ]

        # Free multipliers impose equalities; bounded ones restrict the bias.
        free_intercepts = []
        lower_bounds, upper_bounds = [-inf], [inf]
        threshold = max(1e-7, self.tol ** 0.5)
        for i in range(n):
            low_residual = y[i] - self.epsilon - scores[i]
            high_residual = y[i] + self.epsilon - scores[i]
            alpha_i, alpha_star_i = self.alpha_[i], self.alpha_star_[i]
            cap_i = caps[i]
            threshold = min(threshold, 0.1 * cap_i)

            if threshold < alpha_i < cap_i - threshold:
                free_intercepts.append(low_residual)
            if threshold < alpha_star_i < cap_i - threshold:
                free_intercepts.append(high_residual)
            if alpha_i <= threshold:
                lower_bounds.append(low_residual)
            if alpha_i >= cap_i - threshold:
                upper_bounds.append(low_residual)
            if alpha_star_i <= threshold:
                upper_bounds.append(high_residual)
            if alpha_star_i >= cap_i - threshold:
                lower_bounds.append(high_residual)

        if free_intercepts:
            self.intercept_ = sum(free_intercepts) / len(free_intercepts)
        else:
            lower, upper = max(lower_bounds), min(upper_bounds)
            if not (isfinite(lower) and isfinite(upper) and lower <= upper + 1e-8):
                raise RuntimeError("SVR bias could not be determined from KKT bounds.")
            self.intercept_ = (lower + upper) / 2.0

        self.training_scores_ = [score + self.intercept_ for score in scores]
        self.dual_objective_ = (
            -0.5 * sum(self.dual_coef_[i] * scores[i] for i in range(n))
            - sum(linear[i] * beta[i] for i in range(2 * n))
        )
        norm_squared = sum(self.dual_coef_[i] * scores[i] for i in range(n))
        residuals = [y[i] - self.training_scores_[i] for i in range(n)]
        weighted_loss = sum(caps[i] * max(0.0, abs(residuals[i]) - self.epsilon)
                            for i in range(n))
        self.primal_objective_ = 0.5 * norm_squared + weighted_loss
        self.primal_dual_gap_ = max(0.0, self.primal_objective_ - self.dual_objective_)
        self.relative_gap_ = self.primal_dual_gap_ / (1.0 + abs(self.primal_objective_))
        self.kkt_violation_ = max(max(
            self._multiplier_kkt_violation(residuals[i] - self.epsilon,
                                           self.alpha_[i], caps[i]),
            self._multiplier_kkt_violation(-residuals[i] - self.epsilon,
                                           self.alpha_star_[i], caps[i])
        ) for i in range(n))
        self.converged_ = self.kkt_violation_ <= max(1e-3, 10 * self.tol) and \
            self.relative_gap_ <= max(1e-4, 10 * self.tol)
        return self

    @staticmethod
    def _multiplier_kkt_violation(margin, multiplier, cap):
        threshold = min(1e-7, cap * 1e-6)
        if multiplier <= threshold:
            return max(0.0, margin)
        if multiplier >= cap - threshold:
            return max(0.0, -margin)
        return abs(margin)

    def predict(self, X):
        if not hasattr(self, "X_"):
            raise RuntimeError("Fit SVR before predicting.")

        predictions = []
        for sample in X:
            if len(sample) != len(self.X_[0]):
                raise ValueError("Test feature dimension differs from training.")
            if not all(isfinite(v) for v in sample):
                raise ValueError("Features must be finite.")
            value = self.intercept_
            for i in self.support_indices_:
                value += self.dual_coef_[i] * kernel_value(
                    self.X_[i], sample, self.kernel,
                    degree=self.degree, sigma=self.sigma,
                )
            predictions.append(value)
        return predictions