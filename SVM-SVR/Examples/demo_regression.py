"""Fit epsilon-SVR to seeded sine-wave data with a held-out subset."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from support_vector_methods import EpsilonSVR
from datasets import sine_regression
from metrics import regression_metrics


def main():
    X, y = sine_regression(n=64, noise_sd=0.10, seed=32)
    train_indices = list(range(0, len(X), 2))
    test_indices = list(range(1, len(X), 2))

    X_train = [X[i] for i in train_indices]
    y_train = [y[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    y_test = [y[i] for i in test_indices]

    model = EpsilonSVR(C=3, epsilon=0.10, sigma=0.85, max_sweeps=350).fit(
        X_train, y_train
    )
    print("Test:", regression_metrics(y_test, model.predict(X_test)))
    print(
        "Supports:", len(model.support_indices_),
        "sweeps:", model.n_sweeps_,
        "pairwise-converged:", model.converged_,
    )


if __name__ == "__main__":
    main()
