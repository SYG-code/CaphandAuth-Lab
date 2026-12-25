"""Reusable enrollment profiles for feature-vector authentication."""

from .svm_profiles import (
    ExtractorMismatchError,
    SVMProfile,
    delete_profile,
    fit_profile,
    list_profiles,
    load_profile,
    profile_from_estimator,
    save_profile,
)
from .calibration import CalibrationResult, calibrate_threshold
from .swipe_verification import SwipeDecision, decide_swipe
from .identification import IdentificationResult, identify_swipe

__all__ = [
    "ExtractorMismatchError", "SVMProfile", "delete_profile", "fit_profile", "list_profiles",
    "load_profile", "profile_from_estimator", "save_profile",
    "CalibrationResult", "calibrate_threshold",
    "SwipeDecision", "decide_swipe",
    "IdentificationResult", "identify_swipe",
]
