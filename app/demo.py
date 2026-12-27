"""CPU-only stand-ins for the synthetic preview. No model inference."""

import numpy as np

WINDOW_SIZE = 4


def center_crops(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Use the same central region on every frame instead of detecting or tracking."""
    height, width = frames[0].shape
    top, left = height // 8, width // 8
    return [frame[top:height - top, left:width - left] for frame in frames]


def mean_frames(crops: list[np.ndarray]) -> list[np.ndarray]:
    """Assume identity alignment and average up to four frames from each index."""
    return [
        np.mean(crops[index:index + WINDOW_SIZE], axis=0).astype(np.uint8)
        for index in range(len(crops))
    ]
