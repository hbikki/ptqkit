"""What every storage backend provides, and helpers for URIs."""

from __future__ import annotations

from abc import ABC, abstractmethod

S3_SCHEME = "s3://"
HF_SCHEME = "hf://"


def is_s3(uri: str) -> bool:
    """Is `uri` an s3:// URI?"""
    return str(uri).startswith(S3_SCHEME)


def is_hf(uri: str) -> bool:
    """Is `uri` an hf:// URI?"""
    return str(uri).startswith(HF_SCHEME)


def is_remote(uri: str) -> bool:
    """Is `uri` anything but a local path?"""
    return is_s3(uri) or is_hf(uri)


def join(uri: str, *parts: str) -> str:
    """Join path parts with '/', for local paths and URIs alike."""
    return "/".join([str(uri).rstrip("/"), *[part.strip("/") for part in parts]])


def range_header(start: int | None, length: int | None) -> dict[str, str]:
    """The HTTP Range header for `length` bytes from `start`; nothing for a whole file."""
    if start is None:
        return {}
    if length is None:
        return {"Range": f"bytes={start}-"}
    return {"Range": f"bytes={start}-{start + length - 1}"}


class Backend(ABC):
    """One kind of storage. A `uri` names a file; a `folder` names a directory or prefix."""

    read_only = False

    @abstractmethod
    def list(self, folder: str) -> dict[str, int]:
        """{relative path: size} of every file under `folder` (empty if there is none)."""

    @abstractmethod
    def exists(self, uri: str) -> bool:
        """Is there a file at `uri`?"""

    @abstractmethod
    def read(self, uri: str, start: int | None, length: int | None) -> bytes:
        """The whole file, or `length` bytes of it from `start`."""

    # The rest is for writable backends; `Store` refuses these operations on a read-only one first.
    def write(self, uri: str, data: bytes) -> None:
        """Write a small file."""
        raise NotImplementedError

    def download_file(self, folder: str, relative: str, destination: str) -> None:
        """Copy the file `relative` of `folder` to the local path `destination`."""
        raise NotImplementedError

    def upload_file(self, source: str, folder: str, relative: str) -> None:
        """Copy the local file `source` to `relative` under `folder`."""
        raise NotImplementedError
