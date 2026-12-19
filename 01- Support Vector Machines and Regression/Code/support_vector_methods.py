"""SVM classifiers, regressors, calibration, kernel feature maps, and 2D optimization."""

from multiclass import MultiClassSVM
from optimization import solve_lp_2d, solve_qp_2d
from svm import BinarySVM
from svr import EpsilonSVR
from nu_svm import NuSVC, NuSVR
from one_class_svm import OneClassSVM
from primal_svm import PrimalSVM, LeastSquaresSVM
from direct_multiclass_svm import CrammerSingerSVM, WeightedSVM
from probabilistic_svm import PlattScaling, IsotonicCalibration, pairwise_coupling, sigmoid
from kernel_approximation import NystromFeatures, RandomFourierFeatures

__all__ = [
    "BinarySVM",
    "MultiClassSVM",
    "EpsilonSVR",
    "NuSVC",
    "NuSVR",
    "OneClassSVM",
    "PrimalSVM",
    "LeastSquaresSVM",
    "CrammerSingerSVM",
    "WeightedSVM",
    "PlattScaling",
    "IsotonicCalibration",
    "pairwise_coupling",
    "sigmoid",
    "NystromFeatures",
    "RandomFourierFeatures",
    "solve_lp_2d",
    "solve_qp_2d",
]
