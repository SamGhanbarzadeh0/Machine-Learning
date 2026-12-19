"""Small explicit maps preceding the kernel classifiers."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from feature_maps import center_embedding, linear_map_3d, quadratic_map_3d


def main():
    sample = (1.0, 2.0)
    centers = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)]
    print("Original:", sample)
    print("Linear 3D:", linear_map_3d(sample))
    print("Quadratic 3D:", quadratic_map_3d(sample))
    print("Polynomial centered:", center_embedding(sample, centers, "polynomial", degree=2))
    print("RBF centered:", center_embedding(sample, centers, "rbf", sigma=1.0))


if __name__ == "__main__":
    main()
