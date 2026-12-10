"""Robust mean estimators based on the BT3 spectral trimming method."""

from ._fast_b import Fit as FastBFit
from ._fast_b import fit_fast_b
from ._practical import BT3Fit, confidence_interval_bt3, fit_bt3

__all__ = ["BT3Fit", "FastBFit", "confidence_interval_bt3", "fit_bt3", "fit_fast_b"]
