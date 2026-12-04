"""Write one safetensors file by streaming, so a tensor larger than memory passes through in chunks."""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable, Sequence
from types import TracebackType
from typing import Any, BinaryIO

import numpy as np

from ptqkit.checkpoint.dtypes import DTYPES, numel

_COPY_CHUNK = 64 * 2**20


class Writer:
    """Write one safetensors file tensor by tensor, in the order of `entries`.

    entries: (name, dtype, shape) per tensor. Each tensor is then written whole or in consecutive chunks with
    `write()`. Closing the writer before every tensor is complete is an error.
    """

    def __init__(
        self,
        path: str,
        entries: Iterable[tuple[str, str, Sequence[int]]],
        metadata: dict[str, str] | None = None,
    ) -> None:
        header: dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = metadata
        self._expected: list[tuple[str, int]] = []  # (name, byte length), in file order
        offset = 0
        for name, dtype, shape in entries:
            nbytes = numel(shape) * DTYPES[dtype][1]
            header[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [offset, offset + nbytes],
            }
            self._expected.append((name, nbytes))
            offset += nbytes
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)  # the data section starts on an 8-byte boundary
        self._file: BinaryIO = open(path, "wb")  # noqa: SIM115  closed by close() or __exit__
        self._file.write(struct.pack("<Q", len(blob)))
        self._file.write(blob)
        self._current = 0  # index in _expected of the tensor being written
        self._written = 0  # bytes of it written so far
        self._skip_empty()

    def _skip_empty(self) -> None:
        while self._current < len(self._expected) and self._expected[self._current][1] == 0:
            self._current += 1

    def write(self, name: str, data: np.ndarray | bytes) -> None:
        """The whole tensor, or its next chunk."""
        if self._current >= len(self._expected) or self._expected[self._current][0] != name:
            expected = (
                self._expected[self._current][0]
                if self._current < len(self._expected)
                else "nothing"
            )
            raise ValueError(f"wrote {name}, expected {expected}")
        chunk = data.tobytes() if isinstance(data, np.ndarray) else data
        self._file.write(chunk)
        self._written += len(chunk)
        declared = self._expected[self._current][1]
        if self._written > declared:
            raise ValueError(f"{name}: {self._written} bytes written, {declared} declared")
        if self._written == declared:
            self._current, self._written = self._current + 1, 0
            self._skip_empty()

    def copy(self, name: str, source: BinaryIO, offset: int, nbytes: int) -> None:
        """The whole tensor, read from `nbytes` at `offset` of an open file, a chunk at a time."""
        source.seek(offset)
        remaining = nbytes
        while remaining:
            chunk = source.read(min(_COPY_CHUNK, remaining))
            if not chunk:
                raise ValueError(f"{name}: the file ends {remaining} bytes early")
            self.write(name, chunk)
            remaining -= len(chunk)

    def close(self) -> None:
        """Close the file. Raises ValueError if a declared tensor was not written in full."""
        self._file.close()
        if self._current != len(self._expected):
            raise ValueError(
                f"{self._expected[self._current][0]} and later tensors were not written"
            )

    def __enter__(self) -> Writer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            self._file.close()
