"""Choose the soft-margin penalty on validation data, then test once."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from support_vector_methods import BinarySVM
from datasets import gaussian_classes, stratified_split
from metrics import accuracy


def main():
    X, y = gaussian_classes(
        [(0, 0), (2.5, 0)],
        covariance=((3, -1), (-1, 4)),
        n_per_class=35,
        seed=51,
    )
    X_development, X_test, y_development, y_test = stratified_split(
        X, y, test_fraction=0.25, seed=12
    )
    X_train, X_validation, y_train, y_validation = stratified_split(
        X_development, y_development, test_fraction=0.25, seed=13
    )

    penalties = (0.01, 0.1, 1, 10, 100, 1000)
    print("      C | validation acc | #SV | mean train slack | max KKT residual")
    candidates = []
    for C in penalties:
        try:
            model = BinarySVM(C=C).fit(X_train, y_train)
        except RuntimeError as error:
            print(f"{C:7.2f} | solver did not converge: {error}")
            continue
        mean_slack = sum(model.slack_variables()) / len(X_train)
        validation_accuracy = accuracy(
            y_validation, model.predict(X_validation)
        )
        candidates.append((validation_accuracy, -C, C))
        print(
            f"{C:7.2f} | {validation_accuracy:14.3f} | "
            f"{len(model.support_indices_):3} | {mean_slack:16.3f} | "
            f"{model.kkt_violation():16.4g}"
        )

    if not candidates:
        raise RuntimeError("No SVM candidate met the convergence criterion.")
    selected_C = max(candidates)[2]
    final = BinarySVM(C=selected_C).fit(X_development, y_development)
    held_out_accuracy = accuracy(y_test, final.predict(X_test))
    print(f"Selected C: {selected_C:g}")
    print(f"Held-out test accuracy: {held_out_accuracy:.3f}")


if __name__ == "__main__":
    main()
