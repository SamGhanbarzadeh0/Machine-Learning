"""Seeded synthetic examples for classification and regression."""

import math
import random
from numbers import Integral, Real


def gaussian_classes(
    means, covariance=((2.0, 0.0), (0.0, 2.0)), n_per_class=50, seed=42
):
    means = list(means)
    if not means or any(len(center) != 2 for center in means):
        raise ValueError("Expected nonempty two-dimensional class means.")
    if not all(math.isfinite(v) for center in means for v in center):
        raise ValueError("Class means must be finite.")
    if len(covariance) != 2 or any(len(row) != 2 for row in covariance):
        raise ValueError("Covariance must be 2 by 2.")
    a, b = covariance[0]
    c, d = covariance[1]
    if not all(math.isfinite(v) for v in (a, b, c, d)):
        raise ValueError("Covariance must be finite.")
    if abs(c - b) > 1e-10 or a <= 0:
        raise ValueError("Covariance must be symmetric and positive definite.")
    schur = d - b * b / a
    if not math.isfinite(schur) or schur <= 0:
        raise ValueError("Covariance must be positive definite.")
    if (isinstance(n_per_class, bool) or not isinstance(n_per_class, Integral)
            or n_per_class < 1):
        raise ValueError("n_per_class must be a positive integer.")

    rng = random.Random(seed)
    # lower triangular factor of the covariance matrix
    p = math.sqrt(a)
    q = b / p
    r = math.sqrt(schur)
    X, y = [], []
    for label, center in enumerate(means):
        for _ in range(n_per_class):
            u, v = rng.gauss(0, 1), rng.gauss(0, 1)
            X.append([center[0] + p * u, center[1] + q * u + r * v])
            y.append(label)
    return X, y


def concentric_rings(n_per_class=100, seed=42):
    if (isinstance(n_per_class, bool) or not isinstance(n_per_class, Integral)
            or n_per_class < 1):
        raise ValueError("n_per_class must be a positive integer.")

    rng = random.Random(seed)
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            # square-root sampling gives uniform area density
            radius = (math.sqrt(0.5 * rng.random()) if label == 0
                      else math.sqrt(1 + rng.random()))
            angle = 2 * math.pi * rng.random()
            X.append([radius * math.cos(angle), radius * math.sin(angle)])
            y.append(label)
    return X, y


def xor_classes(n_per_class=100, seed=42):
    if (isinstance(n_per_class, bool) or not isinstance(n_per_class, Integral)
            or n_per_class <= 0 or n_per_class % 2):
        raise ValueError("n_per_class must be a positive even integer.")

    rng = random.Random(seed)
    X, y = [], []
    for label in (0, 1):
        for quadrant in (0, 1):
            for _ in range(n_per_class // 2):
                u, v = rng.random(), rng.random()
                offsets = ((0, 0), (1, 1)) if label == 0 else ((1, 0), (0, 1))
                x0, x1 = offsets[quadrant]
                X.append([u + x0, v + x1])
                y.append(label)
    return X, y


def sine_regression(n=80, noise_sd=0.2, seed=42):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 2:
        raise ValueError("n must be an integer of at least two.")
    if not math.isfinite(noise_sd) or noise_sd < 0:
        raise ValueError("Noise standard deviation must be finite and nonnegative.")

    rng = random.Random(seed)
    X = [[-2 * math.pi + 4 * math.pi * i / (n - 1)] for i in range(n)]
    y = [math.sin(x[0]) + rng.gauss(0, noise_sd) for x in X]
    return X, y


def stratified_split(X, y, test_fraction=0.3, seed=42):
    if not 0 < test_fraction < 1:
        raise ValueError("Test fraction must lie between zero and one.")
    if len(X) == 0 or len(X) != len(y):
        raise ValueError("Expected nonempty paired observations and labels.")
    if any(label is None or (isinstance(label, Real) and not math.isfinite(label))
           for label in y):
        raise ValueError("Labels must be finite.")

    rng = random.Random(seed)
    train, test = [], []
    for label in sorted(set(y)):
        indices = [i for i, value in enumerate(y) if value == label]
        rng.shuffle(indices)
        test_size = max(1, round(test_fraction * len(indices)))
        if test_size >= len(indices):
            raise ValueError("Each class needs at least two samples.")
        test.extend(indices[:test_size])
        train.extend(indices[test_size:])

    rng.shuffle(train)
    rng.shuffle(test)
    return (
        [X[i] for i in train],
        [X[i] for i in test],
        [y[i] for i in train],
        [y[i] for i in test],
    )
