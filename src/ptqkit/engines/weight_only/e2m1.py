"""E2M1, the 4-bit floating-point code that MXFP4 and NVFP4 store weights in.

A code is a sign bit and three bits that name one of eight magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6. Two codes
share a byte, the first of each pair in the low nibble. What a code is worth depends on the format's scales.
"""

from __future__ import annotations

import numpy as np

VALUES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)  # magnitude of each 3-bit code
MAX = 6.0
SIGN_BIT = 8  # bit 3 of a 4-bit code
MAGNITUDE_MASK = 7


def pack(codes: np.ndarray) -> np.ndarray:
    """4-bit codes uint8 [..., n] -> packed uint8 [..., n/2]."""
    packed: np.ndarray = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed


def unpack(packed: np.ndarray) -> np.ndarray:
    """Packed uint8 [..., n/2] -> 4-bit codes uint8 [..., n]."""
    return np.stack((packed & 0xF, packed >> 4), -1).reshape(*packed.shape[:-1], -1)


def decode(codes: np.ndarray) -> np.ndarray:
    """4-bit codes -> float32 values, before any scale."""
    magnitudes = VALUES[codes & MAGNITUDE_MASK]
    values: np.ndarray = np.where(codes & SIGN_BIT, -magnitudes, magnitudes)
    return values
