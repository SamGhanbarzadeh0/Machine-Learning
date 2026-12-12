import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from datasets import (concentric_rings, gaussian_classes, sine_regression,
                      stratified_split, xor_classes)


@pytest.mark.parametrize("covariance", [
    ((1, 0),), ((1, 0, 0), (0, 1, 0)), ((1, 2), (0, 1)),
    ((0, 0), (0, 1)), ((1, 1), (1, 1)), ((1, 2), (2, 1)),
    ((math.nan, 0), (0, 1)), ((1, 0), (0, math.inf)),
])
def test_covariance(covariance):
    with pytest.raises(ValueError):
        gaussian_classes([(0, 0)], covariance=covariance)


@pytest.mark.parametrize("means", [[], [(0,)], [(0, 1, 2)], [(math.nan, 0)]])
def test_class_means(means):
    with pytest.raises(ValueError):
        gaussian_classes(means)


@pytest.mark.parametrize("n", [0, -2, 2.5, True, False])
def test_sample_counts(n):
    with pytest.raises(ValueError):
        gaussian_classes([(0, 0)], n_per_class=n)
    with pytest.raises(ValueError):
        concentric_rings(n_per_class=n)
    with pytest.raises(ValueError):
        xor_classes(n_per_class=n)
    with pytest.raises(ValueError):
        sine_regression(n=n)


def test_xor_even_count():
    with pytest.raises(ValueError):
        xor_classes(n_per_class=3)


@pytest.mark.parametrize("noise", [-1, math.nan, math.inf])
def test_noise(noise):
    with pytest.raises(ValueError):
        sine_regression(noise_sd=noise)


def test_noiseless_sine():
    X, y = sine_regression(n=11, noise_sd=0.0)
    assert y == [math.sin(x[0]) for x in X]


@pytest.mark.parametrize("label", [None, math.nan, math.inf])
def test_split_labels(label):
    with pytest.raises(ValueError):
        stratified_split([[0], [1]], [0, label])


def test_empty_split():
    with pytest.raises(ValueError):
        stratified_split([], [])


@pytest.mark.parametrize("fraction", [0, 1, math.nan, math.inf])
def test_split_fraction(fraction):
    with pytest.raises(ValueError):
        stratified_split([[0], [1]], [0, 0], test_fraction=fraction)


def test_stratification():
    X = [[i] for i in range(20)]
    y = [0] * 12 + [1] * 8
    X_train, X_test, y_train, y_test = stratified_split(X, y, 0.25, seed=42)
    assert y_test.count(0) == 3 and y_test.count(1) == 2
    assert y_train.count(0) == 9 and y_train.count(1) == 6
    train = {row[0] for row in X_train}
    test = {row[0] for row in X_test}
    assert train.isdisjoint(test)
    assert train | test == set(range(20))
    assert all(y[row[0]] == label for row, label in zip(X_train, y_train))
    assert all(y[row[0]] == label for row, label in zip(X_test, y_test))
