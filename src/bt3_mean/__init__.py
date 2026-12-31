"""Robust estimation of population means under heavy tails, with explicit error bounds."""

from ._joint import MeanFit, TwoStepFit, error_factor, fit_mean, fit_means_two_step
from ._interval import mean_interval
from ._several import MeansFit, compare_means, fit_means
from ._fast_b import Fit as FastBFit
from ._fast_b import fit_fast_b
from ._practical import BT3Fit, confidence_interval_bt3, fit_bt3

__version__ = "0.3.0"
__all__ = [
    "fit_mean", "fit_means", "error_factor", "mean_interval", "compare_means",
    "MeanFit", "MeansFit", "TwoStepFit", "fit_means_two_step",
    "BT3Fit", "FastBFit", "confidence_interval_bt3", "fit_bt3", "fit_fast_b",
]
