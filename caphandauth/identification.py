"""Find a unique enrolled identity from one palm swipe's feature vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .svm_profiles import ExtractorMismatchError, SVMProfile, list_profiles, load_profile
from .swipe_verification import decide_swipe


@dataclass(frozen=True)
class IdentificationResult:
    status: str
    matched_user_id: str | None
    candidate_count: int
    profile_count: int
    frame_count: int


def identify_swipe(
    profiles: Iterable[SVMProfile], features, *, minimum_frames: int, minimum_pass_fraction: float,
) -> IdentificationResult:
    """Compare one swipe with each compatible profile; resolve only a unique match.

    Scores from different user-specific SVMs are not ranked against each other.
    Multiple passing profiles remain ambiguous.
    """
    enrolled = tuple(profiles)
    if not enrolled:
        raise ValueError("no profiles for this extractor")
    if len({profile.user_id for profile in enrolled}) != len(enrolled):
        raise ValueError("duplicate user profiles")
    if len({profile.extractor_id for profile in enrolled}) != 1:
        raise ValueError("profiles must use the same feature extractor")

    candidates = []
    frame_count = 0
    for profile in enrolled:
        decision = decide_swipe(
            profile.scores(features), threshold=profile.threshold,
            minimum_frames=minimum_frames, minimum_pass_fraction=minimum_pass_fraction,
        )
        frame_count = decision.frame_count
        if decision.reason == "insufficient_frames":
            return IdentificationResult("insufficient_frames", None, 0, len(enrolled), frame_count)
        if decision.accepted:
            candidates.append(profile.user_id)

    status = "identified" if len(candidates) == 1 else "no_match" if not candidates else "ambiguous"
    return IdentificationResult(
        status=status,
        matched_user_id=candidates[0] if len(candidates) == 1 else None,
        candidate_count=len(candidates),
        profile_count=len(enrolled),
        frame_count=frame_count,
    )


def identify_saved_swipe(
    directory, features, *, extractor_id: str | None, minimum_frames: int, minimum_pass_fraction: float,
) -> IdentificationResult:
    """Search saved profiles using the selected extractor or a single available one."""
    profiles = []
    for user_id in list_profiles(directory):
        try:
            profiles.append(load_profile(directory, user_id, extractor_id=extractor_id))
        except ExtractorMismatchError:
            continue
    return identify_swipe(
        profiles, features, minimum_frames=minimum_frames, minimum_pass_fraction=minimum_pass_fraction,
    )
