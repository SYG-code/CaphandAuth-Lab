"""Choose a profile threshold from independent genuine and impostor scores."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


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
