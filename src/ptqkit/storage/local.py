"""Files on local disk."""

from __future__ import annotations

import os
import shutil

from ptqkit.storage.base import Backend


class LocalBackend(Backend):
    """Directories on local disk."""

    def list(self, folder: str) -> dict[str, int]:
        out = {}
        for root, _, names in os.walk(folder):
            for name in names:
                path = os.path.join(root, name)
                out[os.path.relpath(path, folder).replace(os.sep, "/")] = os.path.getsize(path)
        return out

    def exists(self, uri: str) -> bool:
        return os.path.isfile(uri)

    def read(self, uri: str, start: int | None, length: int | None) -> bytes:
        with open(uri, "rb") as file:
            if start is None:
                return file.read()
            file.seek(start)
            return file.read(length)

    def write(self, uri: str, data: bytes) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(uri)), exist_ok=True)
        with open(uri, "wb") as file:
            file.write(data)

    def download_file(self, folder: str, relative: str, destination: str) -> None:
        shutil.copy2(os.path.join(folder, relative), destination)

    def upload_file(self, source: str, folder: str, relative: str) -> None:
        destination = os.path.join(folder, relative)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copy2(source, destination)
