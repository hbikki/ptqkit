"""Re-derive quantized weights from the source and measure how well a checkpoint reproduces them.

    NVFP4         block scales = E4M3(max|w| per 16 / (6 * weight_scale_2)); FP4 codes = nearest E2M1 of
                  w / scale
    FP8           bytes = E4M3(BF16(w / weight_scale)), the scale as stored or rounded to BF16
    Block FP8     block scales and E4M3 bytes, exactly (ptqkit.engines.modelopt.block_fp8)
    MXFP4         scale bytes and FP4 codes, exactly (ptqkit.engines.weight_only.mxfp4)
    NVFP4, fused  scale bytes and FP4 codes, exactly, given the expert's scale (ptqkit.engines.weight_only.nvfp4)

To add a scheme, add its function here and a branch in `measure()`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from ptqkit import checkpoint
from ptqkit.checkpoint import Checkpoint
from ptqkit.engines.modelopt import block_fp8
from ptqkit.engines.weight_only import e2m1, mxfp4, nvfp4

DEFAULT_ROWS = 256  # output rows of each compared module
NVFP4_BLOCK = 16
FP8_MAX = 448.0  # the largest finite E4M3 value
FUSED_COLUMNS = 256  # inputs of the one expert compared per fused tensor

_TIE_TOLERANCE = 1e-7

Measurement = dict[str, float]


def _e4m3(values: np.ndarray) -> np.ndarray:
    import ml_dtypes

    return values.astype(ml_dtypes.float8_e4m3fn)


def _relative_error(approximation: np.ndarray, reference: np.ndarray) -> float:
    norm = max(float(np.linalg.norm(reference)), 1e-30)
    return float(np.linalg.norm(approximation - reference) / norm)


def _share(equal: np.ndarray) -> float:
    """The share of True in a boolean array; 1.0 for an empty one."""
    return float(np.mean(equal)) if equal.size else 1.0


def nvfp4_module(
    source: Checkpoint, output: Checkpoint, module: str, rows: int = DEFAULT_ROWS
) -> Measurement:
    """Re-derive the block scales and FP4 codes of the first `rows` rows of one NVFP4 module."""
    weight = module + ".weight"
    info = source.meta(weight)
    n_out, n_in = info.shape
    n_rows = min(rows, n_out)
    w = checkpoint.f32(source.read(weight, 0, n_rows * n_in), info.dtype).reshape(n_rows, n_in)
    packed = output.read(weight, 0, n_rows * n_in // 2).reshape(n_rows, n_in // 2)
    codes = e2m1.unpack(packed)
    block_scale = checkpoint.f32(
        output.read(module + ".weight_scale", 0, n_rows * n_in // NVFP4_BLOCK), "F8_E4M3"
    ).reshape(n_rows, n_in // NVFP4_BLOCK)
    global_scale = output.scalar(module + ".weight_scale_2")

    block_max = np.abs(w).reshape(n_rows, -1, NVFP4_BLOCK).max(-1)
    expected_scale = _e4m3(block_max / np.float32(e2m1.MAX * global_scale)).astype(np.float32)
    nonzero = block_max > 0
    scale_match = _share(expected_scale[nonzero] == block_scale[nonzero])

    scale = np.repeat(block_scale, NVFP4_BLOCK, 1) * np.float32(global_scale)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(scale > 0, w / scale, 0).astype(np.float32)
    distance = np.abs(np.minimum(np.abs(scaled), e2m1.MAX)[..., None] - e2m1.VALUES)
    nearest = distance.argmin(-1)
    ordered = np.sort(distance, -1)
    # Exactly halfway between two values: the rounding is implementation-defined, so ties are not counted.
    tie = np.isclose(ordered[..., 0], ordered[..., 1], rtol=0, atol=_TIE_TOLERANCE)
    magnitude_same = nearest == (codes & e2m1.MAGNITUDE_MASK)
    sign_same = (nearest == 0) | (np.signbit(scaled) == (codes >= e2m1.SIGN_BIT))
    same = magnitude_same & sign_same
    dequantized = e2m1.decode(codes) * scale
    return {
        "scale_match": scale_match,
        "code_match": _share(same[~tie]),
        "ties": float(np.mean(tie)),
        "rel_error": _relative_error(dequantized, w),
    }


def _fp8_bytes(weights: np.ndarray, divisor: np.ndarray | np.float32) -> np.ndarray:
    """E4M3 bytes of BF16 weights divided by a scale: the quotient is rounded to BF16, then to FP8."""
    quotient = checkpoint.f32(checkpoint.bf16_bits(weights / divisor), "BF16")
    stored: np.ndarray = _e4m3(np.clip(quotient, -FP8_MAX, FP8_MAX)).view(np.uint8)
    return stored


def fp8_module(
    source: Checkpoint, output: Checkpoint, module: str, rows: int = DEFAULT_ROWS
) -> Measurement:
    """Re-derive the FP8 bytes of the first `rows` rows of one per-tensor FP8 module."""
    weight = module + ".weight"
    info = source.meta(weight)
    n_out, n_in = info.shape
    n_rows = min(rows, n_out)
    w = checkpoint.f32(source.read(weight, 0, n_rows * n_in), info.dtype)
    stored = output.read(weight, 0, n_rows * n_in)
    scale = np.float32(output.scalar(module + ".weight_scale"))
    # An export divides the BF16 weights by the scale it stores in float32, or by that scale rounded to BF16,
    # the dtype of the weights. Measured: ptqkit's exports, made on CPU, reproduce with the first on every
    # byte, and nvidia/GLM-5.3-NVFP4 with the second. A byte differs between the two by one FP8 code at most.
    divisors = (scale, checkpoint.f32(checkpoint.bf16_bits(scale), "BF16"))
    return {
        "byte_match": max(_share(_fp8_bytes(w, divisor) == stored) for divisor in divisors),
        "rel_error": _relative_error(checkpoint.f32(stored, "F8_E4M3") * scale, w),
    }


def fp8_block_module(
    source: Checkpoint, output: Checkpoint, module: str, rows: int = DEFAULT_ROWS
) -> Measurement:
    """Re-derive the first rows of one block-FP8 module, in whole blocks, with their scales."""
    weight = module + ".weight"
    info = source.meta(weight)
    n_out, n_in = info.shape
    whole_blocks = max(block_fp8.BLOCK, rows // block_fp8.BLOCK * block_fp8.BLOCK)
    n_rows = min(n_out, whole_blocks)
    w = checkpoint.f32(source.read(weight, 0, n_rows * n_in), info.dtype).reshape(n_rows, n_in)
    stored = output.read(weight, 0, n_rows * n_in).reshape(n_rows, n_in)
    blocks_out, blocks_in = block_fp8.scale_shape((n_rows, n_in))
    scales = output.read(weight + block_fp8.SCALE_SUFFIX, 0, blocks_out * blocks_in)
    scales = scales.reshape(blocks_out, blocks_in)
    expected, expected_scales = block_fp8.quantize(w)
    return {
        "scale_match": _share(expected_scales == scales),
        "byte_match": float(np.mean(expected == stored)),
        "rel_error": _relative_error(block_fp8.dequantize(stored, scales), w),
    }


@dataclass(frozen=True)
class _ExpertSample:
    """Some inputs of one expert of a fused tensor: the source weights and what the output stores for them."""

    expert: int
    weights: np.ndarray  # float32 [out, inputs]
    packed: np.ndarray  # uint8 [out, inputs / 2]
    block_scale: np.ndarray  # uint8 [out, inputs / block]

    @property
    def nonzero_blocks(self) -> np.ndarray:
        """Which blocks hold a weight that is not zero. An all-zero block's scale is not compared."""
        block = self.weights.shape[1] // self.block_scale.shape[1]
        nonzero: np.ndarray = np.abs(self.weights).reshape(len(self.weights), -1, block).max(-1) > 0
        return nonzero


def _sample_expert(
    source: Checkpoint, output: Checkpoint, name: str, rng: random.Random, block: int
) -> _ExpertSample:
    """One expert of a fused [experts, in, out] tensor, chosen at random, and a run of its inputs."""
    n_experts, n_in, n_out = source.meta(name).shape
    expert = rng.randrange(n_experts)
    width = min(FUSED_COLUMNS, n_in) // block * block
    first = rng.randrange(0, n_in - width + 1, block)
    stored = source.read(name, (expert * n_in + first) * n_out, width * n_out)
    weights = checkpoint.f32(stored, "BF16").reshape(width, n_out).T  # [out, in]

    packed_row = n_in // 2
    packed = output.read(name, expert * n_out * packed_row, n_out * packed_row)
    packed = packed.reshape(n_out, packed_row)[:, first // 2 : (first + width) // 2]
    scale_row = n_in // block
    scale = output.read(name + "_scale", expert * n_out * scale_row, n_out * scale_row)
    scale = scale.reshape(n_out, scale_row)[:, first // block : (first + width) // block]
    return _ExpertSample(expert, weights, packed, scale)


def mxfp4_tensor(
    source: Checkpoint, output: Checkpoint, name: str, rng: random.Random
) -> Measurement:
    """Re-derive some inputs of one expert of a fused MXFP4 tensor."""
    sample = _sample_expert(source, output, name, rng, mxfp4.BLOCK)
    expected_packed, expected_scale = mxfp4.quantize(np.ascontiguousarray(sample.weights))
    nonzero = sample.nonzero_blocks
    return {
        "scale_match": _share(expected_scale[nonzero] == sample.block_scale[nonzero]),
        "code_match": float(np.mean(expected_packed == sample.packed)),
        "rel_error": _relative_error(
            mxfp4.dequantize(sample.packed, sample.block_scale), sample.weights
        ),
        "expert": sample.expert,
    }


def nvfp4_fused_tensor(
    source: Checkpoint, output: Checkpoint, name: str, rng: random.Random
) -> Measurement:
    """Re-derive some inputs of one expert of a fused NVFP4 tensor, given the scale stored for the expert.

    The expert's scale comes from the largest weight of its whole matrix, which is not read here. A wrong one
    shows all the same: the block scales and codes computed with it do not match the stored ones.
    """
    sample = _sample_expert(source, output, name, rng, nvfp4.BLOCK)
    expert_scale = np.float32(output.read(name + "_scale_2", sample.expert, 1)[0])
    expected_packed, expected_scale, _ = nvfp4.quantize(
        np.ascontiguousarray(sample.weights), expert_scale
    )
    nonzero = sample.nonzero_blocks
    return {
        "scale_match": _share(expected_scale[nonzero] == sample.block_scale[nonzero]),
        "code_match": float(np.mean(expected_packed == sample.packed)),
        "rel_error": _relative_error(
            nvfp4.dequantize(sample.packed, sample.block_scale, expert_scale), sample.weights
        ),
        "expert": sample.expert,
    }


def measure(
    scheme: str,
    source: Checkpoint,
    output: Checkpoint,
    name: str,
    *,
    rows: int,
    rng: random.Random,
) -> Measurement:
    """Re-derive one module or tensor with the check of its scheme."""
    if scheme == "nvfp4":
        return nvfp4_module(source, output, name, rows)
    if scheme == "fp8":
        return fp8_module(source, output, name, rows)
    if scheme == "fp8_block":
        return fp8_block_module(source, output, name, rows)
    if scheme == "mxfp4":
        return mxfp4_tensor(source, output, name, rng)
    if scheme == "nvfp4_fused":
        return nvfp4_fused_tensor(source, output, name, rng)
    raise ValueError(f"no bit-wise check for scheme '{scheme}'")
