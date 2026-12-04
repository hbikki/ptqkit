"""The quantization schemes a recipe can apply to a group, and what each one leaves in a checkpoint.

A scheme is a storage format for weights. An engine produces one or more of them; verification and the report read
them back. Everything that depends on the scheme alone (not on the model or the engine) is in this table.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScaleTensor:
    """A tensor the scheme adds next to each quantized weight."""

    suffix: str  # appended to the name of the module or tensor the recipe's group names
    meaning: str
    # An activation scale is calibrated from data; an uncalibrated recipe fixes it at 1.0.
    is_activation_scale: bool = False


@dataclass(frozen=True)
class Scheme:
    """A storage format for quantized weights, and how to judge a checkpoint that uses it."""

    name: str
    summary: str  # one line, for the report's legend
    unit: (
        str  # what a group names for this scheme: "modules" (weights in <name>.weight) or "tensors"
    )
    scale_tensors: tuple[ScaleTensor, ...]
    min_match: float  # share of re-derived scales, codes or bytes that must equal the stored ones
    max_relative_error: (
        float  # of the dequantized weights against the source: a bound of the format
    )
    shown_as: str = ""  # the name for people, when it is not the name in capitals

    @property
    def label(self) -> str:
        """The name as reports show it: NVFP4."""
        return self.shown_as or self.name.upper()


# Measured on ModelOpt exports of GLM-5.3: 100% of scales, codes and bytes on every sampled tensor of the true
# source; a checkpoint made from different weights (the base model against a fine-tune) reached at most 99.3% of
# scales. So 99.99% tells the two apart.
_MODELOPT_MIN_MATCH = 0.9999

NVFP4 = Scheme(
    name="nvfp4",
    summary="NVFP4: 4-bit E2M1 codes, FP8 scale per 16 weights, one global scale per module",
    unit="modules",
    scale_tensors=(
        ScaleTensor(".weight_scale", "block scale, one per 16 weights"),
        ScaleTensor(".input_scale", "activation scale of the module", is_activation_scale=True),
        ScaleTensor(".weight_scale_2", "global weight scale of the module"),
    ),
    min_match=_MODELOPT_MIN_MATCH,
    max_relative_error=0.2,
)

FP8 = Scheme(
    name="fp8",
    summary="FP8 E4M3, one scale per module",
    unit="modules",
    scale_tensors=(
        ScaleTensor(".weight_scale", "weight scale of the module"),
        ScaleTensor(".input_scale", "activation scale of the module", is_activation_scale=True),
    ),
    min_match=_MODELOPT_MIN_MATCH,
    max_relative_error=0.08,
)

# The dense linears of a ModelOpt export, quantized from their weights after the export: see
# ptqkit.engines.modelopt.block_fp8. The rule is this package's own arithmetic, so it reproduces exactly.
# Measured on an attention output projection of GLM-5.2: relative error 0.026.
FP8_BLOCK = Scheme(
    name="fp8_block",
    shown_as="Block FP8",
    summary="Block FP8: E4M3 weights, one float32 scale per 128x128 block of a module's weight",
    unit="modules",
    scale_tensors=(
        ScaleTensor(".weight_scale_inv", "block scale, one per 128x128 weights (float32)"),
    ),
    min_match=1.0,
    max_relative_error=0.08,
)

MXFP4 = Scheme(
    name="mxfp4",
    summary="MXFP4: 4-bit E2M1 codes, power-of-two scale per 32 weights",
    unit="tensors",
    scale_tensors=(
        ScaleTensor("_scale", "block exponent, one per 32 weights (E8M0: 2^(byte - 127))"),
    ),
    min_match=1.0,  # the rule is exact: every byte must reproduce
    max_relative_error=0.2,
)

# The same numbers as NVFP4, in the layout of MXFP4: what the weight-only engine writes for a fused expert
# tensor. It has no activation scale, and its rule is this package's own arithmetic, so it reproduces exactly.
NVFP4_FUSED = Scheme(
    name="nvfp4_fused",
    shown_as="NVFP4",
    summary="NVFP4: 4-bit E2M1 codes, FP8 scale per 16 weights, one float32 scale per expert",
    unit="tensors",
    scale_tensors=(
        ScaleTensor("_scale", "block scale, one per 16 weights (E4M3)"),
        ScaleTensor("_scale_2", "expert scale, one per expert (float32)"),
    ),
    min_match=1.0,
    max_relative_error=0.2,
)

SCHEMES: dict[str, Scheme] = {
    scheme.name: scheme for scheme in (NVFP4, FP8, FP8_BLOCK, MXFP4, NVFP4_FUSED)
}
LABELS = frozenset(scheme.label for scheme in SCHEMES.values())
