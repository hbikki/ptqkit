"""The NVFP4 rule for weights: float32 weights <-> 4-bit E2M1 codes with one FP8 scale per block of 16 and one
float32 scale per matrix.

This is the arithmetic of NVIDIA ModelOpt's NVFP4 weight quantization (`NVFP4QTensor.quantize`) as it runs on a
GPU, in numpy. Every packed byte, block scale and matrix scale it gives equals ModelOpt's: checked on random
matrices and on a slice of Amazon-FMR/Ergo-bf16, which tests/test_engine_weight_only.py holds as a fixture.

  - The matrix scale is max|w| / (6 * 448), computed as max|w| * float32(1 / 2688): what PyTorch's CUDA kernel
    does when a tensor is divided by a number.
  - Each run of 16 inputs of one output row has a block scale, max|w| of the block / (6 * matrix scale), stored
    as E4M3. It is kept within [2^-9, 448], and an all-zero block gets 1.0.
  - w / (block scale * matrix scale) is rounded to the nearest E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6), ties to
    the even code, and anything above 6 becomes 6. A negative value keeps its sign bit when it rounds to zero.
  - Two codes share a byte, the first in the low nibble.

Not ModelOpt's: an all-zero matrix, where ModelOpt divides zero by zero. Here it gets matrix scale 0, block
scales 1.0 and zero codes, which dequantize to zero.
"""

from __future__ import annotations

import numpy as np

from ptqkit import checkpoint
from ptqkit.engines.weight_only import e2m1

BLOCK = 16  # weights that share one block scale
E4M3 = "F8_E4M3"  # the safetensors dtype of the block scales
E4M3_MAX = 448.0
_E4M3_MIN = 2.0**-9  # the smallest positive E4M3 value

# 1 / (6 * 448) in float32: a GPU multiplies by it where a CPU would divide by 2688.
_MATRIX_SCALE_FACTOR = np.float32(1) / np.float32(e2m1.MAX * E4M3_MAX)
# (the value halfway between two neighbouring E2M1 magnitudes, whether a weight exactly there rounds up).
# It rounds up where the upper magnitude has the even code.
_HALFWAY = (
    (0.25, False),
    (0.75, True),
    (1.25, False),
    (1.75, True),
    (2.5, False),
    (3.5, True),
    (5.0, False),
)


def matrix_scale(weights: np.ndarray) -> np.float32:
    """The scale of a whole matrix: max|w| / (6 * 448), as a GPU computes it."""
    largest = np.float32(np.abs(weights).max(initial=0))
    scale: np.float32 = largest * _MATRIX_SCALE_FACTOR
    return scale


def _codes(scaled: np.ndarray) -> np.ndarray:
    """float32 weights divided by their scale -> 4-bit E2M1 codes."""
    magnitude = np.abs(scaled)
    codes = np.zeros(scaled.shape, np.uint8)
    for halfway, rounds_up in _HALFWAY:
        codes += (magnitude >= halfway) if rounds_up else (magnitude > halfway)
    codes |= (scaled < 0).astype(np.uint8) << 3
    return codes


def quantize(
    weights: np.ndarray, scale_2: np.float32 | None = None
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """float32 [out, in] -> (packed uint8 [out, in/2], block scales as E4M3 bytes [out, in/16], matrix scale).

    Blocks run along the last axis, whose length must be a multiple of 16. `scale_2` is the matrix scale to
    use in place of the one of `weights`: for quantizing a part of a matrix whose scale is known.
    """
    n_out, n_in = weights.shape
    if n_in % BLOCK:
        raise ValueError(f"last dimension {n_in} is not a multiple of {BLOCK}")
    weights = np.asarray(weights, np.float32)
    scale_2 = matrix_scale(weights) if scale_2 is None else np.float32(scale_2)
    blocks = weights.reshape(n_out, n_in // BLOCK, BLOCK)
    if scale_2 == 0:  # an all-zero matrix
        ones = checkpoint.e4m3_bits(np.ones(blocks.shape[:2], np.float32))
        return np.zeros((n_out, n_in // 2), np.uint8), ones, scale_2
    block_max = np.abs(blocks).max(-1)
    block_scale = block_max / (np.float32(e2m1.MAX) * scale_2)
    block_scale[block_scale == 0] = 1
    stored = checkpoint.e4m3_bits(np.clip(block_scale, np.float32(_E4M3_MIN), np.float32(E4M3_MAX)))
    step = checkpoint.f32(stored, E4M3) * scale_2
    codes = _codes(blocks / step[..., None]).reshape(n_out, n_in)
    return e2m1.pack(codes), stored, scale_2


def dequantize(packed: np.ndarray, block_scale: np.ndarray, scale_2: np.float32) -> np.ndarray:
    """(packed [out, in/2], E4M3 bytes [out, in/16], matrix scale) -> float32 [out, in]."""
    step = np.repeat(checkpoint.f32(block_scale, E4M3) * np.float32(scale_2), BLOCK, -1)
    weights: np.ndarray = e2m1.decode(e2m1.unpack(packed)) * step
    return weights
