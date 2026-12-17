"""Private local storage with opaque keys and restrictive permissions."""

from __future__ import annotations

import contextlib
import hashlib
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


@dataclass(frozen=True)
class StoredFile:
    key: str
    path: Path
    size_bytes: int
    checksum_sha256: str


class StorageError(Exception):
    pass


class PrivateStorage:
    def __init__(self, root: Path, *, subdir: str) -> None:
        self.root = root.resolve()
        self.subdir = subdir
        self.base = (self.root / subdir).resolve()
        self.base.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _resolve(self, key: str) -> Path:
        if not key or key.startswith(("/", "\\")) or ".." in key.split("/"):
            raise StorageError("unsafe storage key")
        path = (self.base / key).resolve()
        try:
            path.relative_to(self.base)
        except ValueError as exc:
            raise StorageError("storage key escapes root") from exc
        return path

    def new_key(self, prefix: str, extension: str = "") -> str:
        if not prefix.replace("-", "").replace("_", "").isalnum():
            raise StorageError("invalid key prefix")
        if extension and not extension.startswith("."):
            raise StorageError("extension must start with dot")
        return f"{prefix}/{uuid.uuid4().hex}{extension}"

    def write_stream(self, key: str, chunks: Iterator[bytes], *, max_bytes: int) -> StoredFile:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = path.with_suffix(path.suffix + ".part")
        digest = hashlib.sha256()
        size = 0
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                for chunk in chunks:
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > max_bytes:
                        raise StorageError("uploaded file exceeds configured limit")
                    digest.update(chunk)
                    handle.write(chunk)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        return StoredFile(key=key, path=path, size_bytes=size, checksum_sha256=digest.hexdigest())

    def write_bytes(self, key: str, data: bytes) -> StoredFile:
        return self.write_stream(key, iter([data]), max_bytes=max(len(data), 1))

    def path_for(self, key: str) -> Path:
        return self._resolve(key)

    def exists(self, key: str) -> bool:
        try:
            return self._resolve(key).is_file()
        except StorageError:
            return False

    def open_read(self, key: str) -> BinaryIO:
        return self._resolve(key).open("rb")

    def delete(self, key: str) -> bool:
        try:
            path = self._resolve(key)
        except StorageError:
            return False
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError:
            return False

    def checksum(self, key: str) -> str:
        digest = hashlib.sha256()
        with self._resolve(key).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
