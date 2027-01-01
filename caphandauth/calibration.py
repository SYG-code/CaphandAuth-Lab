"""Choose a profile threshold from independent genuine and impostor scores."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np

from .svm_profiles import SVMProfile, save_profile


def _scores(values, label: str) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError(f"{label} scores must be a nonempty 1D array of finite numbers")
    return scores


@dataclass(frozen=True)
class CalibrationResult:
    threshold: float
    max_observed_far: float
    observed_far: float
    observed_frr: float
    genuine_count: int
    impostor_count: int


@dataclass(frozen=True)
class ProfileCalibrationPreview:
    profile: SVMProfile
    result: CalibrationResult
    current_far: float
    current_frr: float


def check_validation_files(genuine, impostor) -> None:
    """Reject two paths to the same validation file, including filesystem aliases."""
    genuine, impostor = Path(genuine), Path(impostor)
    if genuine.resolve() == impostor.resolve():
        raise ValueError("genuine and impostor validation files must differ")
    try:
        same_file = genuine.samefile(impostor)
    except FileNotFoundError:
        return  # The reader reports which input is missing.
    if same_file:
        raise ValueError("genuine and impostor validation files must differ")


def calibrate_threshold(genuine_scores, impostor_scores, *, max_observed_far: float) -> CalibrationResult:
    """Find the lowest threshold whose observed impostor acceptance meets the limit.

    Scores at or above the threshold are accepted. A threshold just above an
    impostor score excludes all impostors with that tied score. The reported
    rates describe only the supplied validation rows, not population error.
    """
    genuine = _scores(genuine_scores, "genuine")
    impostor = _scores(impostor_scores, "impostor")
    if not math.isfinite(max_observed_far) or not 0 <= max_observed_far <= 1:
        raise ValueError("max_observed_far must be a finite number between 0 and 1")

    allowed = math.floor(max_observed_far * len(impostor))
    # Compare candidate fractions directly so a decimal such as 0.29 is not
    # rounded down to 28 rows out of 100 by floating-point multiplication.
    if allowed < len(impostor) and (allowed + 1) / len(impostor) <= max_observed_far:
        allowed += 1
    elif allowed / len(impostor) > max_observed_far:
        allowed -= 1
    if allowed == len(impostor):
        threshold = float(min(np.min(genuine), np.min(impostor)))
    else:
        cutoff = np.sort(impostor)[len(impostor) - allowed - 1]
        threshold = float(np.nextafter(cutoff, np.inf))
        if not math.isfinite(threshold):
            raise ValueError("cannot place a finite threshold above the maximum impostor score")

    observed_far = float(np.count_nonzero(impostor >= threshold) / len(impostor))
    observed_frr = float(np.count_nonzero(genuine < threshold) / len(genuine))
    return CalibrationResult(
        threshold=threshold,
        max_observed_far=max_observed_far,
        observed_far=observed_far,
        observed_frr=observed_frr,
        genuine_count=len(genuine),
        impostor_count=len(impostor),
    )


def preview_profile_calibration(
    profile: SVMProfile, genuine_features, impostor_features, *, max_observed_far: float,
) -> ProfileCalibrationPreview:
    """Compare the current threshold and a proposed threshold on the same samples."""
    genuine = profile.scores(genuine_features)
    impostor = profile.scores(impostor_features)
    result = calibrate_threshold(genuine, impostor, max_observed_far=max_observed_far)
    return ProfileCalibrationPreview(
        profile=profile,
        result=result,
        current_far=float(np.count_nonzero(impostor >= profile.threshold) / len(impostor)),
        current_frr=float(np.count_nonzero(genuine < profile.threshold) / len(genuine)),
    )


def save_profile_calibration(directory, preview: ProfileCalibrationPreview) -> Path:
    """Save the proposed threshold if the profile still matches the preview."""
    updated = replace(preview.profile, threshold=preview.result.threshold)
    return save_profile(directory, updated, replace=True, expected=preview.profile)
