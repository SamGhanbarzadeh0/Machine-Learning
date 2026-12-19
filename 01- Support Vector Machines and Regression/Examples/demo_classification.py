"""Held-out examples for linear, polynomial and Gaussian SVMs."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from support_vector_methods import BinarySVM, MultiClassSVM
from datasets import (
    concentric_rings,
    gaussian_classes,
    stratified_split,
    xor_classes,
)
from metrics import accuracy, confusion_matrix, roc_auc


def evaluate_binary(title, X, y, **options):
    X_train, X_test, y_train, y_test = stratified_split(X, y, seed=17)
    model = BinarySVM(**options).fit(X_train, y_train)
    prediction = model.predict(X_test)
    auc = roc_auc(y_test, model.decision_function(X_test))
    print(
        f"{title}: accuracy={accuracy(y_test, prediction):.3f}; AUC={auc:.3f}; "
        f"support={len(model.support_indices_)}; "
        f"KKT_max={model.kkt_violation():.3g}; converged={model.converged_}"
    )


def main():
    X, y = gaussian_classes([(-5, 0), (5, 0)], n_per_class=35)
    evaluate_binary("Linear soft-margin", X, y, C=1.0, kernel="linear")
    evaluate_binary("Hard-margin", X, y, C=None, kernel="linear")

    X, y = xor_classes(70)
    evaluate_binary("XOR / polynomial", X, y, C=10, kernel="polynomial", degree=2)

    X, y = concentric_rings(40)
    evaluate_binary("Rings / RBF", X, y, C=20, kernel="rbf", sigma=0.5)

    X, y = gaussian_classes([(-5, 4), (5, -4), (10, 5)], n_per_class=25)
    X_train, X_test, y_train, y_test = stratified_split(X, y)
    for strategy in ("ovo", "ovr"):
        model = MultiClassSVM(strategy, C=5.0).fit(X_train, y_train)
        prediction = model.predict(X_test)
        labels, matrix = confusion_matrix(y_test, prediction)
        print(
            f"Multiclass {strategy}: {accuracy(y_test, prediction):.3f}; "
            f"labels={labels}; matrix={matrix}"
        )


if __name__ == "__main__":
    main()
