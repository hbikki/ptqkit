"""The MXFP4 rule: float32 weights <-> 4-bit E2M1 codes with one power-of-two scale per block of 32.

This is the format of Amazon-FMR/Ergo. The rule was found by reproducing Amazon-FMR/Ergo from
Amazon-FMR/Ergo-bf16: every scale byte and every FP4 code of the sampled experts matches
(tests/test_engine_weight_only.py holds a slice of both as a fixture).

  - Each run of 32 inputs of one output row shares a scale 2^e, with e the smallest integer such that
    max|w| <= 6 * 2^e. It is stored as e + 127 (E8M0).
  - w / 2^e is rounded to the nearest E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6), ties to the even mantissa.
    A value that rounds to zero gets no sign bit.
  - Two codes share a byte, the first in the low nibble.

Not checked against the reference: an all-zero block (none was found there). It gets scale byte 0 and zero codes.
"""

from __future__ import annotations

import numpy as np

from ptqkit.engines.weight_only import e2m1

BLOCK = 32  # weights that share one scale
E8M0_BIAS = 127

# Index: twice an E2M1 magnitude (0, 1, 2, 3, 4, 6, 8, 12). Value: its code.
_CODE_OF_TWICE = np.zeros(13, np.uint8)
_CODE_OF_TWICE[[0, 1, 2, 3, 4, 6, 8, 12]] = np.arange(8)


def quantize(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 [..., n] -> (packed uint8 [..., n/2], scale uint8 [..., n/32]).

    Blocks run along the last axis, whose length must be a multiple of 32.
    """
    length = weights.shape[-1]
    if length % BLOCK:
        raise ValueError(f"last dimension {length} is not a multiple of {BLOCK}")
    magnitude = np.abs(weights).reshape(*weights.shape[:-1], length // BLOCK, BLOCK)
    block_max = magnitude.max(-1)
    # block_max = mantissa * 2^exponent with mantissa in [0.5, 1), and 6 * 2^e = 0.75 * 2^(e+3).
    mantissa, exponent = np.frexp(block_max)
    scale_exponent = np.clip(
        np.where(block_max > 0, exponent - 3 + (mantissa > 0.75), -E8M0_BIAS), -E8M0_BIAS, E8M0_BIAS
    ).astype(np.int32)
    # Exact: a power-of-two scale only changes the exponent.
    scaled = np.ldexp(magnitude, -scale_exponent[..., None])
    # Twice the rounded value. np.rint rounds halves to even, which on each of E2M1's three step sizes
    # (0.5 below 2, 1 below 4, 2 above) is the even mantissa.
    twice = np.where(
        scaled < 2,
        np.rint(scaled * 2),
        np.where(scaled < 4, np.rint(scaled) * 2, np.rint(scaled * 0.5) * 4),
    )
    codes = _CODE_OF_TWICE[twice.astype(np.intp)].reshape(weights.shape)
    codes |= ((weights < 0) & (codes != 0)).astype(np.uint8) << 3
    return e2m1.pack(codes), (scale_exponent + E8M0_BIAS).astype(np.uint8)


def dequantize(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """(packed [..., n/2], scale [..., n/32]) -> float32 [..., n]."""
    exponent = np.repeat(scale.astype(np.int32) - E8M0_BIAS, BLOCK, -1)
    weights: np.ndarray = np.ldexp(e2m1.decode(e2m1.unpack(packed)), exponent).astype(np.float32)
    return weights
