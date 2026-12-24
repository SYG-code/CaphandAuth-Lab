"""One finite inlier score per frame, in input order."""

import math

import numpy as np


def score_vector(values, *, expected=None):
    """Accept NumPy or PyTorch outputs of shape (N,) or (N, 1)."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    scores = np.asarray(values, dtype=float)
    if scores.ndim == 2 and scores.shape[1] == 1:
        scores = scores[:, 0]
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected a non-empty vector of finite scores")
    if expected is not None and len(scores) != expected:
        raise ValueError(f"Expected {expected} scores, got {len(scores)}")
    return scores


def decide_scores(scores, threshold):
    """Higher means more like the enrolled user. Equality is a match."""
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError("Expected a finite threshold")
    return (score_vector(scores) >= threshold).tolist()
