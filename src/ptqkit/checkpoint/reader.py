"""Read a checkpoint of safetensors shards by byte range, from a local folder or a remote prefix."""

from __future__ import annotations

import json
import struct
from typing import Any, NamedTuple, Protocol

import numpy as np

from ptqkit.checkpoint.dtypes import DTYPES, f32
from ptqkit.checkpoint.layout import INDEX, SHARD_SUFFIX

_LENGTH_PREFIX = 8  # a safetensors file starts with the header's length as a little-endian uint64


class TensorInfo(NamedTuple):
    """Where one tensor lives."""

    dtype: str
    shape: list[int]
    offset: int  # byte offset of its data in `file`
    nbytes: int
    file: str


class TensorHeader(NamedTuple):
    """What a shard header says about one tensor. Two tensors with equal headers have the same layout."""

    dtype: str
    shape: list[int]
    nbytes: int


class ShardHeader(NamedTuple):
    """The header of one safetensors file."""

    tensors: dict[str, dict[str, Any]]  # name -> {"dtype", "shape", "data_offsets"}
    data_start: int  # byte offset of the data section
    metadata: dict[str, str] | None


class ByteStore(Protocol):
    """What a `Checkpoint` needs from storage; `ptqkit.storage.Store` provides it."""

    def list(self, uri: str) -> dict[str, int]:
        """{relative path: size} of every file under `uri`."""

    def read(self, uri: str, start: int | None = None, length: int | None = None) -> bytes:
        """The whole file at `uri`, or `length` bytes of it from `start`."""


def _parse_header(blob: bytes) -> tuple[dict[str, dict[str, Any]], dict[str, str] | None]:
    tensors = json.loads(blob)
    metadata = tensors.pop("__metadata__", None)
    return tensors, metadata


def read_shard_header(path: str) -> ShardHeader:
    """The header of a local safetensors file."""
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(_LENGTH_PREFIX), "little")
        tensors, metadata = _parse_header(file.read(length))
    return ShardHeader(tensors, _LENGTH_PREFIX + length, metadata)


class Checkpoint:
    """A directory or remote prefix of safetensors shards, with or without model.safetensors.index.json."""

    def __init__(self, store: ByteStore, uri: str) -> None:
        self.store = store
        self.uri = str(uri).rstrip("/")
        self.files = store.list(self.uri)
        self._headers: dict[str, ShardHeader] = {}
        self.weight_map: dict[str, str]
        if INDEX in self.files:
            self.weight_map = self.json(INDEX)["weight_map"]
        else:  # single-file or index-less export: read every shard's header
            self.weight_map = {}
            for shard in sorted(name for name in self.files if name.endswith(SHARD_SUFFIX)):
                self.weight_map.update(dict.fromkeys(self.header(shard).tensors, shard))

    def join(self, relative: str) -> str:
        """The URI of a file of the checkpoint."""
        return f"{self.uri}/{relative}"

    def json(self, relative: str) -> Any:
        """A JSON file of the checkpoint, parsed."""
        return json.loads(self.store.read(self.join(relative)))

    def header(self, shard: str) -> ShardHeader:
        """The header of one shard; read once."""
        if shard not in self._headers:
            uri = self.join(shard)
            length = struct.unpack("<Q", self.store.read(uri, 0, _LENGTH_PREFIX))[0]
            tensors, metadata = _parse_header(self.store.read(uri, _LENGTH_PREFIX, length))
            self._headers[shard] = ShardHeader(tensors, _LENGTH_PREFIX + length, metadata)
        return self._headers[shard]

    def meta(self, name: str) -> TensorInfo:
        """Where a tensor lives: dtype, shape, byte offset in its file, byte length, file."""
        shard = self.weight_map[name]
        header = self.header(shard)
        entry = header.tensors[name]
        begin, end = entry["data_offsets"]
        return TensorInfo(
            entry["dtype"], list(entry["shape"]), header.data_start + begin, end - begin, shard
        )

    def all_meta(self) -> dict[str, TensorHeader]:
        """The header entry of every tensor; reads each shard's header once."""
        out = {}
        for name, shard in self.weight_map.items():
            entry = self.header(shard).tensors[name]
            begin, end = entry["data_offsets"]
            out[name] = TensorHeader(entry["dtype"], list(entry["shape"]), end - begin)
        return out

    def raw(self, name: str, start: int = 0, length: int | None = None) -> bytes:
        """Bytes [start, start + length) of a tensor's data."""
        info = self.meta(name)
        length = info.nbytes - start if length is None else length
        if start < 0 or length < 0 or start + length > info.nbytes:
            raise ValueError(f"{name}: bytes {start}+{length} outside its {info.nbytes}")
        if not length:
            return b""
        return self.store.read(self.join(info.file), info.offset + start, length)

    def read(self, name: str, start: int = 0, count: int | None = None) -> np.ndarray:
        """Elements [start, start + count) of the flattened tensor, in its storage dtype."""
        info = self.meta(name)
        storage_dtype, item_size = DTYPES[info.dtype]
        count = info.nbytes // item_size - start if count is None else count
        return np.frombuffer(self.raw(name, start * item_size, count * item_size), storage_dtype)

    def scalar(self, name: str) -> float:
        """The first element of a tensor, as a float."""
        return float(f32(self.read(name, 0, 1), self.meta(name).dtype)[0])
