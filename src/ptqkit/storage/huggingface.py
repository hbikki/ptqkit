"""Hugging Face repositories, read-only: hf://org/model[@revision][/sub/dir]."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from ptqkit.errors import UsageError
from ptqkit.storage.base import HF_SCHEME, Backend, range_header

_HF_TIMEOUT_SECONDS = 300


class HuggingFaceBackend(Backend):
    """Read-only: hf://org/model[@revision][/sub/dir]. Uses $HF_TOKEN when set (gated repos)."""

    read_only = True
    _HOST = "https://huggingface.co"

    def __init__(self) -> None:
        self._listings: dict[tuple[str, str], dict[str, int]] = {}  # (repo, revision) -> files

    @staticmethod
    def _split(uri: str) -> tuple[str, str, str]:
        """(org/model, revision, path inside the repo)."""
        org, _, rest = str(uri)[len(HF_SCHEME) :].strip("/").partition("/")
        name, _, path = rest.partition("/")
        name, _, revision = name.partition("@")
        return f"{org}/{name}", revision or "main", path

    @staticmethod
    def _open(url: str, headers: dict[str, str] | None = None) -> Any:
        if not url.startswith("https://"):
            raise UsageError(f"refusing to fetch {url}: not https")
        all_headers = {"User-Agent": "ptqkit", **(headers or {})}
        token = os.environ.get("HF_TOKEN")
        if token:
            all_headers["Authorization"] = "Bearer " + token
        # The scheme was checked above: https only.
        request = urllib.request.Request(url, headers=all_headers)  # noqa: S310
        return urllib.request.urlopen(request, timeout=_HF_TIMEOUT_SECONDS)  # noqa: S310

    def _repo_files(self, repo: str, revision: str) -> dict[str, int]:
        if (repo, revision) not in self._listings:
            files: dict[str, int] = {}
            url: str | None = f"{self._HOST}/api/models/{repo}/tree/{revision}?recursive=1"
            while url:
                with self._open(url) as response:
                    entries = json.load(response)
                    links = (response.headers.get("Link") or "").split(",")
                files.update({e["path"]: e["size"] for e in entries if e["type"] == "file"})
                following = [link for link in links if 'rel="next"' in link]
                url = following[0].split(";")[0].strip(" <>") if following else None
            self._listings[repo, revision] = files
        return self._listings[repo, revision]

    def list(self, folder: str) -> dict[str, int]:
        repo, revision, path = self._split(folder)
        prefix = path.rstrip("/") + "/" if path else ""
        files = self._repo_files(repo, revision)
        return {
            name[len(prefix) :]: size for name, size in files.items() if name.startswith(prefix)
        }

    def exists(self, uri: str) -> bool:
        folder, _, name = str(uri).rpartition("/")
        return name in self.list(folder)

    def read(self, uri: str, start: int | None, length: int | None) -> bytes:
        repo, revision, path = self._split(uri)
        headers = range_header(start, length)
        with self._open(f"{self._HOST}/{repo}/resolve/{revision}/{path}", headers) as response:
            body: bytes = response.read()
        return body
