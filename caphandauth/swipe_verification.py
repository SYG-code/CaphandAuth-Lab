"""Combine per-frame SVM decisions into one explicitly configured swipe decision."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class SwipeDecision:
    accepted: bool
    reason: str
    frame_count: int
    passed_frames: int
    pass_fraction: float
    minimum_frames: int
    minimum_pass_fraction: float


def decide_swipe(scores, *, threshold: float, minimum_frames: int, minimum_pass_fraction: float) -> SwipeDecision:
    """Accept one swipe when enough frames meet the profile threshold.

    A single call represents one capture attempt. The caller chooses both policy
    limits; this function does not estimate a swipe-level error rate.
    """
    if isinstance(minimum_frames, bool) or not isinstance(minimum_frames, int) or minimum_frames < 1:
        raise ValueError("minimum_frames must be a positive integer")
    if not math.isfinite(minimum_pass_fraction) or not 0 < minimum_pass_fraction <= 1:
        raise ValueError("minimum_pass_fraction must be a finite number above 0 and at most 1")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be a nonempty 1D array of finite numbers")

    frame_count = int(values.size)
    passed_frames = int(np.count_nonzero(values >= threshold))
    pass_fraction = passed_frames / frame_count
    if frame_count < minimum_frames:
        reason = "insufficient_frames"
    elif pass_fraction < minimum_pass_fraction:
        reason = "below_required_fraction"
    else:
        reason = "accepted"
    return SwipeDecision(
        accepted=reason == "accepted",
        reason=reason,
        frame_count=frame_count,
        passed_frames=passed_frames,
        pass_fraction=pass_fraction,
        minimum_frames=minimum_frames,
        minimum_pass_fraction=minimum_pass_fraction,
    )
