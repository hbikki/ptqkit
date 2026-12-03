"""safetensors dtypes as numpy arrays.

Tensors are kept in their storage dtype: BF16 as its uint16 bits and FP8 as its uint8 bits, so both pass
through byte for byte. `f32()` turns either into float32 values.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

# safetensors dtype -> (numpy storage dtype, bytes per element)
DTYPES: dict[str, tuple[Any, int]] = {
    "BOOL": (np.bool_, 1),
    "U8": (np.uint8, 1),
    "I8": (np.int8, 1),
    "F8_E4M3": (np.uint8, 1),
    "F8_E5M2": (np.uint8, 1),
    "I16": (np.int16, 2),
    "U16": (np.uint16, 2),
    "F16": (np.float16, 2),
    "BF16": (np.uint16, 2),
    "I32": (np.int32, 4),
    "U32": (np.uint32, 4),
    "F32": (np.float32, 4),
    "I64": (np.int64, 8),
    "U64": (np.uint64, 8),
    "F64": (np.float64, 8),
}


def f32(array: np.ndarray, dtype: str) -> np.ndarray:
    """Storage array -> float32 values."""
    if dtype == "BF16":
        return (array.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F8_E4M3":
        import ml_dtypes

        values: np.ndarray = array.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        return values
    return array.astype(np.float32)


def bf16_bits(values: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, round to nearest, ties to even (what torch's .to(bfloat16) does)."""
    bits = np.ascontiguousarray(values, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def e4m3_bits(values: np.ndarray) -> np.ndarray:
    """float32 -> FP8 E4M3 bytes, round to nearest, ties to even (what torch's .to(float8_e4m3fn) does)."""
    import ml_dtypes

    bits: np.ndarray = values.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return bits


def numel(shape: Sequence[int]) -> int:
    """Number of elements of a tensor of this shape (1 for a scalar)."""
    return int(np.prod(shape, dtype=np.int64)) if len(shape) else 1
