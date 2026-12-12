"""Numerical checks for the elementary SVM and SVR implementations."""

import math
import unittest
import sys
from pathlib import Path
from xml.etree import ElementTree

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from support_vector_methods import BinarySVM, EpsilonSVR, MultiClassSVM, solve_lp_2d, solve_qp_2d
from baselines import LeastSquaresLinearClassifier
from datasets import concentric_rings, gaussian_classes, stratified_split
from feature_maps import center_embedding, linear_map_3d, quadratic_map_3d
from kernels import gram_matrix, kernel_value
from metrics import accuracy, precision_recall_f1, regression_metrics, roc_auc


class KernelTests(unittest.TestCase):
    def test_kernel_symmetry_and_values(self):
        x, y = [1.0, 2.0], [3.0, 4.0]
        self.assertEqual(kernel_value(x, y, "linear"), 11.0)
        self.assertEqual(kernel_value(x, y, "polynomial", degree=2), 144.0)
        self.assertAlmostEqual(kernel_value(x, x, "rbf", sigma=2), 1.0)
        self.assertAlmostEqual(kernel_value(x, y, "rbf", sigma=2), math.exp(-1.0))

        gram = gram_matrix([x, y], "rbf", sigma=2)
        self.assertEqual(gram[0][1], gram[1][0])


class BinaryTests(unittest.TestCase):
    def test_separable_hard_margin(self):
        X = [[-3, 0], [-2, 0], [2, 0], [3, 0]]
        y = [0, 0, 1, 1]
        model = BinarySVM(C=None, max_iter=1000).fit(X, y)
        self.assertEqual(model.predict(X), y)
        self.assertAlmostEqual(model.coef_[0], 0.5, delta=1e-2)
        self.assertLess(model.kkt_violation(), 2e-2)

    def test_nonseparable_hard_margin_fails(self):
        with self.assertRaisesRegex(ValueError, "Unbounded hard-margin"):
            BinarySVM(C=None).fit([[0, 0], [0, 0]], [-1, 1])

    def test_linear_generalization_and_holdout(self):
        X, y = gaussian_classes([(-4, 0), (4, 0)], n_per_class=25)
        X_train, X_test, y_train, y_test = stratified_split(X, y)
        model = BinarySVM(C=1.0).fit(X_train, y_train)
        self.assertGreater(accuracy(y_test, model.predict(X_test)), 0.95)
        self.assertGreater(len(model.support_vectors_), 0)

    def test_nonlinear_rings(self):
        X, y = concentric_rings(35, seed=7)
        X_train, X_test, y_train, y_test = stratified_split(X, y)
        model = BinarySVM(C=10, kernel="rbf", sigma=0.5).fit(X_train, y_train)
        self.assertGreater(accuracy(y_test, model.predict(X_test)), 0.90)


class MulticlassTests(unittest.TestCase):
    def test_three_classes_both_strategies(self):
        X, y = gaussian_classes([(-7, 0), (7, 0), (0, 9)], n_per_class=18)
        X_train, X_test, y_train, y_test = stratified_split(X, y)
        for strategy in ("ovo", "ovr"):
            model = MultiClassSVM(strategy, C=2.0).fit(X_train, y_train)
            self.assertGreater(accuracy(y_test, model.predict(X_test)), 0.9)

    def test_four_classes(self):
        centers = [(-8, -8), (-8, 8), (8, -8), (8, 8)]
        X, y = gaussian_classes(centers, n_per_class=10)
        X_train, X_test, y_train, y_test = stratified_split(X, y)
        model = MultiClassSVM("ovo", C=2.0).fit(X_train, y_train)
        self.assertEqual(len(model.models_), 6)
        self.assertGreater(accuracy(y_test, model.predict(X_test)), 0.9)


class SVRTests(unittest.TestCase):
    def test_linear_regression(self):
        X = [[i / 3] for i in range(-15, 16)]
        y = [2 * sample[0] + 0.7 for sample in X]
        model = EpsilonSVR(
            C=10, epsilon=0.05, kernel="linear", max_sweeps=450
        ).fit(X, y)
        test_samples = [[i / 5] for i in range(-20, 21)]
        expected = [2 * i / 5 + 0.7 for i in range(-20, 21)]
        self.assertLess(
            regression_metrics(expected, model.predict(test_samples))["rmse"], 0.2
        )

    def test_rbf_sine(self):
        X = [[i * 0.24] for i in range(-12, 13)]
        y = [math.sin(sample[0]) for sample in X]
        model = EpsilonSVR(
            C=4, epsilon=0.04, sigma=0.65, max_sweeps=450
        ).fit(X, y)
        self.assertLess(regression_metrics(y, model.predict(X))["rmse"], 0.2)


class OptimizerTests(unittest.TestCase):
    def test_lp_box(self):
        point, value = solve_lp_2d([-1, -2], [], [], lb=[0, 0], ub=[1, 3])
        self.assertEqual(point, (1, 3))
        self.assertEqual(value, -7)

    def test_qp_unconstrained(self):
        point, value = solve_qp_2d([[2, 0], [0, 2]], [-4, -6], [], [])
        self.assertAlmostEqual(point[0], 2)
        self.assertAlmostEqual(point[1], 3)
        self.assertAlmostEqual(value, -13)


class EvaluationTests(unittest.TestCase):
    def test_negative_one_positive_one_labels(self):
        truth = [-1, -1, 1, 1]
        prediction = [1, -1, 1, -1]
        scores = precision_recall_f1(truth, prediction, positive_label=1)
        self.assertEqual((scores["tp"], scores["fp"], scores["fn"]), (1, 1, 1))
        self.assertAlmostEqual(scores["f1"], 0.5)
        self.assertAlmostEqual(roc_auc(truth, [-2, 0, 1, 2], positive_label=1), 1.0)


class AdditionalTests(unittest.TestCase):
    def test_degenerate_identical_points_soft_margin(self):
        X, y = [[0, 0], [0, 0]], [-1, 1]
        model = BinarySVM(C=1.0).fit(X, y)
        self.assertAlmostEqual(model.alpha_[0], 1.0)
        self.assertAlmostEqual(model.alpha_[1], 1.0)
        self.assertTrue(model.converged_)

    def test_slack_and_primal_margin(self):
        X, y = [[-2, 0], [-1, 0], [1, 0], [2, 0]], [-1, -1, 1, 1]
        model = BinarySVM(C=4.0).fit(X, y)
        self.assertTrue(all(0 <= slack < 0.01 for slack in model.slack_variables()))
        weights, intercept = model.coef_, model.intercept_
        for sample, score in zip(X, model.decision_function(X)):
            expected = sum(a * b for a, b in zip(weights, sample)) + intercept
            self.assertAlmostEqual(score, expected, places=7)

    def test_least_squares_baseline(self):
        X = [[-3, 1], [-2, -1], [2, 1], [3, -1]]
        y = [0, 0, 1, 1]
        model = LeastSquaresLinearClassifier().fit(X, y)
        self.assertEqual(model.predict(X), y)

    def test_explicit_feature_maps(self):
        self.assertEqual(linear_map_3d([1, 2]), (1, 2, 8))
        self.assertEqual(quadratic_map_3d([1, 2]), (1, 4, 2 * math.sqrt(2)))
        x, z = [1, 2], [-3, 4]
        self.assertAlmostEqual(
            sum(a * b for a, b in zip(quadratic_map_3d(x), quadratic_map_3d(z))),
            sum(a * b for a, b in zip(x, z)) ** 2
        )
        embedded = center_embedding(
            [1, 2], [[2, 1]], kind="polynomial", degree=2, homogeneous=True
        )
        self.assertEqual(embedded, [16])

    def test_svg_is_valid_xml(self):
        folder = Path(__file__).resolve().parent.parent / "Figures"
        for name in ("linear_margin.svg", "rbf_rings.svg", "svr_sine.svg"):
            root = ElementTree.parse(folder / name).getroot()
            self.assertTrue(root.tag.endswith("svg"))

    def test_svr_exact_constant(self):
        X = [[i] for i in range(-4, 5)]
        y = [2.5] * len(X)
        model = EpsilonSVR(C=1, epsilon=0.1).fit(X, y)
        self.assertTrue(all(abs(value - 2.5) < 0.11 for value in model.predict(X)))
        self.assertAlmostEqual(sum(model.dual_coef_), 0, places=7)

    def test_negative_parameter_validation(self):
        with self.assertRaises(ValueError):
            BinarySVM(C=0)
        with self.assertRaises(ValueError):
            EpsilonSVR(C=-1)
        with self.assertRaises(ValueError):
            kernel_value([1], [1], kind="rbf", sigma=0)

    def test_reproducible_split(self):
        X, y = gaussian_classes([(-3, 0), (3, 0)], n_per_class=20, seed=9)
        first = stratified_split(X, y, seed=12)
        second = stratified_split(X, y, seed=12)
        self.assertEqual(first, second)
        self.assertEqual(len(first[0]) + len(first[1]), len(X))


if __name__ == "__main__":
    unittest.main()
