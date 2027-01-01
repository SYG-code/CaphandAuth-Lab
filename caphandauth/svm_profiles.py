"""Persist and evaluate one-class SVM enrollment profiles without pickle."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import json
import math
import os
import re
import tempfile
import zipfile

import numpy as np


_USER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_KERNELS = {"linear", "poly", "rbf"}
_ARCHIVE_KEYS = {"metadata.npy", "support_vectors.npy", "dual_coef.npy"}
MAX_PROFILE_ARCHIVE_BYTES = 64 * 1024 * 1024
_MAX_UNPACKED_BYTES = 128 * 1024 * 1024


class ExtractorMismatchError(ValueError):
    """The saved profile was produced by a different feature extractor."""


class ProfileChangedError(ValueError):
    """The saved profile differs from the version used to prepare an update."""


def _validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not _USER_ID.fullmatch(user_id):
        raise ValueError("user_id must be 1–64 ASCII letters, digits, dots, '_' or '-', starting with a letter or digit")
    return user_id


def _matrix(features, expected_dim: int | None = None) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("features must be a nonempty 2D numeric matrix")
    if expected_dim is not None and matrix.shape[1] != expected_dim:
        raise ValueError(f"feature dimension mismatch: expected {expected_dim}, got {matrix.shape[1]}")
    if not np.isfinite(matrix).all():
        raise ValueError("features contain NaN or infinity")
    return matrix


@dataclass(frozen=True)
class SVMProfile:
    """A fitted SVM template plus the extractor identity and acceptance threshold."""

    user_id: str
    extractor_id: str
    kernel: str
    gamma: float
    degree: int
    coef0: float
    threshold: float
    intercept: float
    support_vectors: np.ndarray
    dual_coef: np.ndarray

    def __post_init__(self) -> None:
        _validate_user_id(self.user_id)
        if not isinstance(self.extractor_id, str) or not 1 <= len(self.extractor_id) <= 128:
            raise ValueError("extractor_id must contain 1–128 characters")
        if self.kernel not in _KERNELS:
            raise ValueError("only linear, poly and rbf kernels are supported")
        if not isinstance(self.degree, int) or self.degree < 1:
            raise ValueError("degree must be a positive integer")
        for name in ("gamma", "coef0", "threshold", "intercept"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.gamma <= 0:
            raise ValueError("gamma must be positive")
        vectors = np.array(_matrix(self.support_vectors), dtype=np.float64, copy=True)
        coef = np.array(self.dual_coef, dtype=np.float64, copy=True)
        if coef.ndim != 1 or len(coef) != len(vectors) or not np.isfinite(coef).all():
            raise ValueError("dual_coef must contain one finite value per support vector")
        vectors.setflags(write=False)
        coef.setflags(write=False)
        object.__setattr__(self, "support_vectors", vectors)
        object.__setattr__(self, "dual_coef", coef)

    @property
    def feature_count(self) -> int:
        return self.support_vectors.shape[1]

    def scores(self, features) -> np.ndarray:
        """Return scores in the same direction as sklearn's decision_function."""
        samples = _matrix(features, self.feature_count)
        dots = samples @ self.support_vectors.T
        if self.kernel == "linear":
            kernel_values = dots
        elif self.kernel == "poly":
            kernel_values = (self.gamma * dots + self.coef0) ** self.degree
        else:
            distances = (
                np.sum(samples * samples, axis=1)[:, None]
                + np.sum(self.support_vectors * self.support_vectors, axis=1)[None, :]
                - 2 * dots
            )
            kernel_values = np.exp(-self.gamma * np.maximum(distances, 0))
        result = kernel_values @ self.dual_coef + self.intercept
        if not np.isfinite(result).all():
            raise ValueError("non-finite SVM score; check feature scale")
        return result

    def verify(self, features) -> np.ndarray:
        """Return one decision per feature row; equality passes the threshold."""
        return self.scores(features) >= self.threshold


def fit_profile(
    user_id: str,
    extractor_id: str,
    features,
    *,
    kernel: str = "rbf",
    nu: float = 0.1,
    gamma: str | float = "scale",
    degree: int = 3,
    threshold: float = 0.0,
) -> SVMProfile:
    """Enroll a user from feature rows using sklearn's OneClassSVM."""
    from sklearn.svm import OneClassSVM

    samples = _matrix(features)
    if len(samples) < 2:
        raise ValueError("enrollment needs at least two feature rows")
    if kernel not in _KERNELS:
        raise ValueError("only linear, poly and rbf kernels are supported")
    estimator = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma, degree=degree).fit(samples)
    return profile_from_estimator(user_id, extractor_id, estimator, threshold=threshold)


def profile_from_estimator(user_id: str, extractor_id: str, estimator, *, threshold: float = 0.0) -> SVMProfile:
    """Convert a fitted sklearn SVM or the project's SVMOneClassClassifier."""
    from sklearn.svm import OneClassSVM

    model = getattr(estimator, "clf", estimator)
    if not isinstance(model, OneClassSVM) or not hasattr(model, "support_vectors_"):
        raise ValueError("expected a fitted sklearn OneClassSVM")
    return SVMProfile(
        user_id=_validate_user_id(user_id),
        extractor_id=extractor_id,
        kernel=model.kernel,
        gamma=float(model._gamma),
        degree=int(model.degree),
        coef0=float(model.coef0),
        threshold=float(threshold),
        intercept=float(model.intercept_[0]),
        support_vectors=np.array(model.support_vectors_, dtype=np.float64, copy=True),
        dual_coef=np.array(model.dual_coef_[0], dtype=np.float64, copy=True),
    )


def _profile_path(directory, user_id: str) -> Path:
    return Path(directory) / profile_filename(user_id)


def profile_filename(user_id: str) -> str:
    return f"{_validate_user_id(user_id)}.npz"


def publish_new_file(temporary: Path, target: Path) -> None:
    """Publish a prepared file on the same filesystem, with no replacement."""
    if os.name == "nt":
        temporary.rename(target)
    else:
        os.link(temporary, target)


def _require_current_profile(directory, expected: SVMProfile) -> None:
    try:
        current = load_profile(directory, expected.user_id, extractor_id=None)
    except FileNotFoundError as error:
        raise ProfileChangedError("profile changed since the update was prepared") from error
    for field in fields(expected):
        if not np.array_equal(getattr(expected, field.name), getattr(current, field.name)):
            raise ProfileChangedError("profile changed since the update was prepared")


def save_profile(directory, profile: SVMProfile, *, replace: bool = False, expected: SVMProfile | None = None) -> Path:
    """Save atomically, optionally checking the previously observed profile before replacing it."""
    if expected is not None and (not replace or expected.user_id != profile.user_id):
        raise ValueError("expected profile must refer to the profile being replaced")
    target = _profile_path(directory, profile.user_id)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if target.exists() and not replace:
        raise FileExistsError(f"profile already exists: {profile.user_id}; pass replace=True to enroll again")
    metadata = {
        "schema_version": 1,
        "user_id": profile.user_id,
        "extractor_id": profile.extractor_id,
        "kernel": profile.kernel,
        "gamma": profile.gamma,
        "degree": profile.degree,
        "coef0": profile.coef0,
        "threshold": profile.threshold,
        "intercept": profile.intercept,
    }
    metadata_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    handle, temporary_name = tempfile.mkstemp(prefix=".profile-", suffix=".npz", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as output:
            np.savez_compressed(
                output,
                metadata=np.frombuffer(metadata_bytes, dtype=np.uint8),
                support_vectors=profile.support_vectors,
                dual_coef=profile.dual_coef,
            )
            output.flush()
            os.fsync(output.fileno())
        if expected is not None:
            _require_current_profile(directory, expected)
        if replace:
            os.replace(temporary_name, target)
        else:
            publish_new_file(Path(temporary_name), target)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return target


def load_profile(directory, user_id: str, *, extractor_id: str | None) -> SVMProfile:
    """Load a numeric profile. Pass None to inspect its stored extractor identity."""
    with _profile_path(directory, user_id).open("rb") as stream:
        return read_profile_archive(stream, user_id, extractor_id=extractor_id)


def _check_numeric_members(archive: zipfile.ZipFile) -> None:
    members = archive.infolist()
    if (
        len(members) != len(_ARCHIVE_KEYS)
        or {item.filename for item in members} != _ARCHIVE_KEYS
        or sum(item.file_size for item in members) > _MAX_UNPACKED_BYTES
    ):
        raise ValueError("profile archive has unexpected contents or size")
    for info in members:
        with archive.open(info) as member:
            version = np.lib.format.read_magic(member)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(member)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(member)
            else:
                raise ValueError("unsupported profile array version")
            dimensions = 2 if info.filename == "support_vectors.npy" else 1
            if len(shape) != dimensions or any(size <= 0 for size in shape) or dtype.kind not in "biuf":
                raise ValueError("invalid profile array layout")
            length = math.prod(shape) * dtype.itemsize
            if length != info.file_size - member.tell():
                raise ValueError("profile array data does not match its declared size")
            if info.filename == "metadata.npy" and (dtype != np.dtype(np.uint8) or length > 64 * 1024):
                raise ValueError("invalid profile metadata array")


def read_profile_archive(stream, user_id: str, *, extractor_id: str | None = None) -> SVMProfile:
    """Validate and decode a numeric profile from an already open binary stream."""
    _validate_user_id(user_id)
    if stream.seek(0, os.SEEK_END) > MAX_PROFILE_ARCHIVE_BYTES:
        raise ValueError("profile archive is too large")
    stream.seek(0)
    try:
        with zipfile.ZipFile(stream) as archive:
            _check_numeric_members(archive)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            metadata = json.loads(bytes(archive["metadata"]).decode("utf-8"))
            if not isinstance(metadata, dict) or metadata.get("schema_version") != 1 or metadata.get("user_id") != user_id:
                raise ValueError("profile schema or user ID mismatch")
            if extractor_id is not None and metadata.get("extractor_id") != extractor_id:
                raise ExtractorMismatchError("extractor ID mismatch; use the same feature extractor as enrollment")
            return SVMProfile(
                user_id=user_id,
                extractor_id=metadata["extractor_id"],
                kernel=metadata["kernel"],
                gamma=float(metadata["gamma"]),
                degree=metadata["degree"],
                coef0=float(metadata["coef0"]),
                threshold=float(metadata["threshold"]),
                intercept=float(metadata["intercept"]),
                support_vectors=np.array(archive["support_vectors"], dtype=np.float64, copy=True),
                dual_coef=np.array(archive["dual_coef"], dtype=np.float64, copy=True),
            )
    except (
        zipfile.BadZipFile, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError,
        EOFError, OverflowError, NotImplementedError, RuntimeError,
    ) as error:
        raise ValueError("invalid profile archive") from error


def list_profiles(directory) -> list[str]:
    root = Path(directory)
    if not root.exists():
        return []
    return sorted(path.stem for path in root.glob("*.npz") if _USER_ID.fullmatch(path.stem))


def delete_profile(directory, user_id: str) -> None:
    _profile_path(directory, user_id).unlink()
