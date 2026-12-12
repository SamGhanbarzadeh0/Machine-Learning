"""Generate the classification and regression SVG figures."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from support_vector_methods import BinarySVM, EpsilonSVR
from datasets import concentric_rings, gaussian_classes, sine_regression
from svgplot import classification_svg, regression_svg


def main():
    folder = Path(__file__).resolve().parent.parent / "Figures"
    folder.mkdir(exist_ok=True)

    X, y = gaussian_classes([(-4, 0), (4, 0)], n_per_class=28, seed=8)
    model = BinarySVM(C=2).fit(X, y)
    classification_svg(
        folder / "linear_margin.svg", model, X, y,
        "Linear SVM and functional margins",
    )

    X, y = concentric_rings(55, seed=4)
    model = BinarySVM(C=15, kernel="rbf", sigma=0.4).fit(X, y)
    classification_svg(
        folder / "rbf_rings.svg", model, X, y,
        "RBF kernel SVM on concentric rings",
    )

    X, y = sine_regression(n=45, noise_sd=0.13, seed=11)
    model = EpsilonSVR(C=5, epsilon=0.10, sigma=0.8).fit(X, y)
    dense = [[-6.3 + 12.6 * i / 199] for i in range(200)]
    regression_svg(
        folder / "svr_sine.svg", X, y, dense, model.predict(dense),
        "Epsilon-insensitive support vector regression",
    )

    print("Generated:", ", ".join(path.name for path in sorted(folder.glob("*.svg"))))


if __name__ == "__main__":
    main()
