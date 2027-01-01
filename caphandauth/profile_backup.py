"""Portable, versioned backups of local numeric enrollment profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
import json
import os
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
import zipfile
import zlib

from .svm_profiles import (
    MAX_PROFILE_ARCHIVE_BYTES, list_profiles, profile_filename, publish_new_file, read_profile_archive,
)


BACKUP_EXTENSION = ".caphandbackup"
_MANIFEST = "manifest.json"
_SCHEMA = {"format": "caphandauth.profile-backup", "version": 1}
_MAX_PROFILES = 1024
_MAX_PROFILE_BYTES = 256 * 1024 * 1024
_MAX_MANIFEST_BYTES = 4096


class ProfileBackupError(ValueError):
    """An actionable backup or restore error."""


@dataclass(frozen=True)
class BackupEntry:
    user_id: str
    extractor_id: str
    threshold: float
    payload: bytes = field(repr=False, compare=False)


@dataclass(frozen=True)
class ProfileBackup:
    entries: tuple[BackupEntry, ...]


@dataclass(frozen=True)
class RestoreResult:
    restored: tuple[str, ...]
    skipped: tuple[str, ...]


def _portable_filename(user_id: str) -> str:
    name = profile_filename(user_id)
    if PureWindowsPath(name).is_reserved():
        raise ValueError("reserved Windows filename")
    return name


def _load_entry(user_id: str, payload: bytes) -> BackupEntry:
    try:
        _portable_filename(user_id)
        profile = read_profile_archive(BytesIO(payload), user_id)
    except (ValueError, OSError, zlib.error) as error:
        raise ProfileBackupError(f"档案「{user_id}」损坏或名称与格式不受支持。请检查原档案。") from error
    return BackupEntry(profile.user_id, profile.extractor_id, profile.threshold, payload)


def _check_names(user_ids) -> None:
    used = set()
    for user_id in user_ids:
        try:
            name = _portable_filename(user_id).casefold()
        except ValueError as error:
            raise ProfileBackupError(f"档案名「{user_id}」无法在 Windows 上使用。") from error
        if name in used:
            raise ProfileBackupError("档案名称在 Windows 上重复，大小写不同也视为同名。")
        used.add(name)


def create_profile_backup(directory: Path, destination: Path) -> int:
    """Save a new backup file as a single unit and return the number of profiles."""
    directory, destination = Path(directory), Path(destination)
    users = list_profiles(directory)
    if not users:
        raise ProfileBackupError("当前目录没有可备份的已注册档案。")
    if len(users) > _MAX_PROFILES:
        raise ProfileBackupError("当前目录的档案过多，无法打包到同一个备份文件。")
    _check_names(users)
    if destination.exists() or destination.is_symlink():
        raise ProfileBackupError("此备份文件已存在。请换一个文件名，以便保留旧备份。")

    try:
        with TemporaryDirectory(prefix=".profile-backup-", dir=destination.parent) as temporary:
            prepared = Path(temporary) / "backup"
            remaining = _MAX_PROFILE_BYTES
            with prepared.open("wb") as stream:
                with zipfile.ZipFile(stream, "w") as archive:
                    archive.writestr(_MANIFEST, json.dumps(_SCHEMA).encode("utf-8"))
                    for user_id in users:
                        name = _portable_filename(user_id)
                        source = directory / name
                        if source.is_symlink():
                            raise ProfileBackupError(f"档案「{user_id}」是文件链接。请选择包含原档案的目录。")
                        limit = min(remaining, MAX_PROFILE_ARCHIVE_BYTES)
                        with source.open("rb") as profile_file:
                            payload = profile_file.read(limit + 1)
                        if len(payload) > limit:
                            raise ProfileBackupError("档案超过备份文件的大小上限。")
                        _load_entry(user_id, payload)
                        archive.writestr(name, payload)
                        remaining -= len(payload)
                stream.flush()
                os.fsync(stream.fileno())
            publish_new_file(prepared, destination)
    except FileExistsError as error:
        raise ProfileBackupError("此备份文件已存在。请换一个文件名，以便保留旧备份。") from error
    except OSError as error:
        raise ProfileBackupError("无法读取档案或保存备份。请检查文件位置、剩余空间和读写权限。") from error
    return len(users)


def read_profile_backup(source: Path) -> ProfileBackup:
    """Read a validated snapshot of the complete backup before any profile is written."""
    try:
        with Path(source).open("rb") as stream:
            if stream.seek(0, os.SEEK_END) > _MAX_PROFILE_BYTES + 2 * 1024 * 1024:
                raise ProfileBackupError("备份文件超过大小上限。")
            with zipfile.ZipFile(stream) as archive:
                members = archive.infolist()
                manifests = [item for item in members if item.filename == _MANIFEST]
                profiles = [item for item in members if item.filename != _MANIFEST]
                if len(manifests) != 1 or not 1 <= len(profiles) <= _MAX_PROFILES:
                    raise ProfileBackupError("备份目录不完整。请选择由 CaphandAuth 生成的档案备份文件。")
                if manifests[0].file_size > _MAX_MANIFEST_BYTES or json.loads(archive.read(manifests[0])) != _SCHEMA:
                    raise ProfileBackupError("备份格式或版本不受支持。")
                if (
                    sum(item.file_size for item in profiles) > _MAX_PROFILE_BYTES
                    or any(item.file_size > MAX_PROFILE_ARCHIVE_BYTES for item in profiles)
                ):
                    raise ProfileBackupError("备份中的档案超过大小上限。")
                for item in profiles:
                    if not item.filename.endswith(".npz") or item.orig_filename != item.filename:
                        raise ProfileBackupError("备份中包含无法识别的档案文件。")
                user_ids = [item.filename[:-4] for item in profiles]
                _check_names(user_ids)
                entries = tuple(_load_entry(user, archive.read(item)) for user, item in zip(user_ids, profiles))
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError, UnicodeError, RuntimeError, zlib.error) as error:
        raise ProfileBackupError("无法读取备份。请检查文件是否完整，然后重新选择。") from error
    return ProfileBackup(entries)


def _existing_filenames(directory: Path) -> set[str]:
    try:
        return {path.name.casefold() for path in directory.iterdir()}
    except FileNotFoundError:
        return set()


def conflicting_profiles(backup: ProfileBackup, directory: Path) -> tuple[str, ...]:
    names = _existing_filenames(Path(directory))
    return tuple(entry.user_id for entry in backup.entries if _portable_filename(entry.user_id).casefold() in names)


def restore_profile_backup(backup: ProfileBackup, directory: Path) -> RestoreResult:
    """Stage all new files, then publish each atomically without replacing any existing file."""
    directory = Path(directory)
    restored = []
    skipped = []
    try:
        skipped.extend(conflicting_profiles(backup, directory))
        pending = [entry for entry in backup.entries if entry.user_id not in skipped]
        if pending:
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            with TemporaryDirectory(prefix=".profile-restore-", dir=directory) as temporary:
                staging = Path(temporary)
                for entry in pending:
                    with (staging / _portable_filename(entry.user_id)).open("xb") as stream:
                        stream.write(entry.payload)
                        stream.flush()
                        os.fsync(stream.fileno())
                for entry in pending:
                    name = _portable_filename(entry.user_id)
                    try:
                        publish_new_file(staging / name, directory / name)
                    except FileExistsError:
                        skipped.append(entry.user_id)
                    else:
                        restored.append(entry.user_id)
    except OSError as error:
        raise ProfileBackupError(
            f"恢复中断，已写入 {len(restored)} 个档案。请检查剩余空间和写入权限后重试。"
        ) from error
    return RestoreResult(tuple(restored), tuple(skipped))
