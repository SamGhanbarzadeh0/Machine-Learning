"""Represent a near-vertical line using unit tangent and normal vectors."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from math import hypot


def normal_and_tangent_from_slope(slope):
    """Return unit vectors for the line y=slope*x+b."""
    length = hypot(1.0, slope)
    tangent = (1.0 / length, slope / length)
    normal = (-slope / length, 1.0 / length)
    return tangent, normal


def main():
    tangent, normal = normal_and_tangent_from_slope(-500.0)
    print("Unit tangent:", tangent)
    print("Unit normal:", normal)
    print("Dot product:", sum(a * b for a, b in zip(tangent, normal)))


if __name__ == "__main__":
    main()
