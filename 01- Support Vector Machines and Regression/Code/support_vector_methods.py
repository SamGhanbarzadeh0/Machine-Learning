"""Numerical implementations of classification, regression and 2D optimization."""

from multiclass import MultiClassSVM
from optimization import solve_lp_2d, solve_qp_2d
from svm import BinarySVM
from svr import EpsilonSVR
from nu_svm import NuSVC, NuSVR
from one_class_svm import OneClassSVM
from primal_svm import PrimalSVM, LeastSquaresSVM
from direct_multiclass_svm import CrammerSingerSVM, WeightedSVM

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
    "solve_lp_2d",
    "solve_qp_2d",
]
