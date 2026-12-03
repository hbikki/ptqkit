"""`Store`: files and folders at local paths, s3:// URIs and hf:// repos behind one interface.

It picks a backend from the URI and adds what is common to all of them: copying a whole folder in parallel,
continuing an interrupted download, checking sizes after a copy, and sending a completion marker last.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from ptqkit.errors import StorageError, UsageError
from ptqkit.storage.base import S3_SCHEME, Backend, is_hf, is_s3
from ptqkit.storage.huggingface import HuggingFaceBackend
from ptqkit.storage.local import LocalBackend
from ptqkit.storage.s3 import S3Backend


class Store:
    """Files and folders at local paths, s3:// URIs and hf:// repos.

    profile: the AWS profile for s3:// URIs; None uses the default credential chain.
    workers: files copied in parallel by `download` and `upload`.
    """

    def __init__(self, profile: str | None = None, workers: int = 16) -> None:
        self.profile = profile
        self.workers = workers
        self._local = LocalBackend()
        self._s3 = S3Backend(profile)
        self._hf = HuggingFaceBackend()

    def _backend(self, uri: str) -> Backend:
        if is_s3(uri):
            return self._s3
        if is_hf(uri):
            return self._hf
        return self._local

    def _writable(self, uri: str) -> Backend:
        backend = self._backend(uri)
        if backend.read_only:
            raise UsageError(f"{uri} is read-only; write to a local path or {S3_SCHEME}")
        return backend

    def list(self, uri: str) -> dict[str, int]:
        """{relative path: size} of every file under a directory or prefix (empty if there is none)."""
        return self._backend(uri).list(uri)

    def exists(self, uri: str) -> bool:
        """Is there a file at `uri`?"""
        return self._backend(uri).exists(uri)

    def read(self, uri: str, start: int | None = None, length: int | None = None) -> bytes:
        """The whole file, or `length` bytes of it from `start`."""
        return self._backend(uri).read(uri, start, length)

    def write(self, uri: str, data: bytes) -> None:
        """Write a small file."""
        self._writable(uri).write(uri, data)

    def download(self, uri: str, dest: str, exclude: Iterable[str] = ()) -> dict[str, int]:
        """Copy a directory or prefix into the local directory `dest`.

        A file already there with the right size is kept, so an interrupted download continues.
        Returns {relative path: size} of what `dest` now holds from `uri`.
        """
        backend = self._backend(uri)
        if backend.read_only:
            raise UsageError(
                f"{uri} is read by byte range for verify, report and doctor; to quantize it, download "
                "it first (huggingface-cli download) and pass the local path"
            )
        skipped = set(exclude)
        files = {name: size for name, size in self.list(uri).items() if name not in skipped}
        if not files:
            raise FileNotFoundError(f"nothing under {uri}")

        def have(name: str) -> bool:
            path = os.path.join(dest, name)
            return os.path.isfile(path) and os.path.getsize(path) == files[name]

        todo = [name for name in files if not have(name)]
        for name in todo:
            os.makedirs(os.path.dirname(os.path.join(dest, name)) or dest, exist_ok=True)
        with ThreadPoolExecutor(self.workers) as pool:
            list(
                pool.map(
                    lambda name: backend.download_file(uri, name, os.path.join(dest, name)), todo
                )
            )
        wrong = [name for name in files if os.path.getsize(os.path.join(dest, name)) != files[name]]
        if wrong:
            raise StorageError(f"size mismatch after download from {uri}: {wrong[:5]}")
        return files

    def upload(self, src_dir: str, uri: str, last: Iterable[str] = ()) -> dict[str, int]:
        """Copy the local directory `src_dir` to a directory or prefix.

        The files named in `last` go after all the others, in order: a reader that finds them knows the rest is
        complete. Returns {relative path: size} of what was in `src_dir`.
        """
        backend = self._writable(uri)
        files = self.list(src_dir)
        if backend is self._local and os.path.realpath(uri) == os.path.realpath(src_dir):
            return files  # the output was written in place
        last = tuple(last)
        markers = [name for name in last if name in files]
        first = sorted(name for name in files if name not in last)

        def send(name: str) -> None:
            backend.upload_file(os.path.join(src_dir, name), uri, name)

        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(send, first))
        arrived = self.list(uri)
        wrong = [name for name in first if arrived.get(name) != files[name]]
        if wrong:
            raise StorageError(f"size mismatch after upload to {uri}: {wrong[:5]}")
        for name in markers:
            send(name)
        return files
