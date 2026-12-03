"""Checkpoints on disk and in object storage: safetensors as raw bytes, without torch.

layout    names of the files in a checkpoint folder
dtypes    safetensors dtypes as numpy arrays
reader    Checkpoint: read tensors by byte range, locally or remotely
writer    Writer: write a shard by streaming
"""

from ptqkit.checkpoint.dtypes import DTYPES, bf16_bits, e4m3_bits, f32, numel
from ptqkit.checkpoint.layout import INDEX
from ptqkit.checkpoint.reader import (
    Checkpoint,
    ShardHeader,
    TensorHeader,
    TensorInfo,
    read_shard_header,
)
from ptqkit.checkpoint.writer import Writer

__all__ = [
    "DTYPES",
    "INDEX",
    "Checkpoint",
    "ShardHeader",
    "TensorHeader",
    "TensorInfo",
    "Writer",
    "bf16_bits",
    "e4m3_bits",
    "f32",
    "numel",
    "read_shard_header",
]
