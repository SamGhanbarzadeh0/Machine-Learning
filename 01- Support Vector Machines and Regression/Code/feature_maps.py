"""Two-dimensional feature maps and kernel-center embeddings."""

from math import sqrt

from kernels import check_kernel, dot, kernel_value


def linear_map_3d(x):
    if len(x) != 2:
        raise ValueError("Expected two features.")
    return (x[0], x[1], 2 * x[0] + 3 * x[1])


def quadratic_map_3d(x):
    """Explicit features for the homogeneous quadratic kernel."""
    if len(x) != 2:
        raise ValueError("Expected two features.")
    return (x[0] ** 2, x[1] ** 2, sqrt(2) * x[0] * x[1])


def center_embedding(
    x, centers, kind="rbf", degree=2, sigma=1.0, homogeneous=False
):
    check_kernel(kind, sigma, degree)
    if kind == "polynomial" and homogeneous:
        return [dot(x, center) ** degree for center in centers]
    return [kernel_value(x, center, kind, degree=degree, sigma=sigma)
            for center in centers]
