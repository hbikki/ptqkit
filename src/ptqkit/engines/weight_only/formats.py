"""What each weight-only format leaves in a checkpoint for one fused expert tensor.

A tensor `<name>` stored [experts, in, out] in BF16 becomes

    <name>            uint8 [experts, out, in/2]   two E2M1 codes per byte
    <name><suffix>    one tensor per scale of the format

Each expert's matrix is stored transposed, [out, in], so the weights that share a block scale are a run of
inputs of one output. This is the layout of Amazon-FMR/Ergo, which the MXFP4 format reproduces byte for byte.
NVFP4 keeps it and adds its second scale, so a loader of one needs little to read the other.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ptqkit.engines.weight_only import mxfp4, nvfp4

PACKED_DTYPE = "U8"


@dataclass(frozen=True)
class Scale:
    """A scale tensor written next to the codes."""

    suffix: str  # appended to the name of the expert tensor
    dtype: str  # safetensors dtype
    per_block: bool  # [experts, out, in/block] if True; one value per expert, [experts], if False


@dataclass(frozen=True)
class WeightFormat:
    """One format: its rule, and the tensors it writes."""

    scheme: str  # the name a recipe uses
    label: str  # the name for people
    quant_method: str  # what the output's config.json declares in quantization_config
    block: int  # inputs that share a block scale
    scales: tuple[Scale, ...]
    # float32 [out, in] -> the packed codes, then one value per scale, in the order of `scales`
    quantize: Callable[[np.ndarray], tuple[Any, ...]]
    # Output size over the BF16 size of the source, with a little room: what the disk plan uses.
    output_ratio: float

    def tensors(self, name: str, shape: Sequence[int]) -> list[tuple[str, str, list[int]]]:
        """(name, dtype, shape) of what a fused [experts, in, out] tensor becomes: the codes, then the scales."""
        experts, n_in, n_out = shape
        entries = [(name, PACKED_DTYPE, [experts, n_out, n_in // 2])]
        for scale in self.scales:
            scale_shape = [experts, n_out, n_in // self.block] if scale.per_block else [experts]
            entries.append((name + scale.suffix, scale.dtype, scale_shape))
        return entries


MXFP4 = WeightFormat(
    scheme="mxfp4",
    label="MXFP4",
    quant_method="mxfp4",
    block=mxfp4.BLOCK,
    scales=(Scale("_scale", "U8", per_block=True),),
    quantize=mxfp4.quantize,
    # Ergo: 583 GiB of MXFP4 from 2064 GiB of BF16 is 0.28.
    output_ratio=0.30,
)

NVFP4 = WeightFormat(
    scheme="nvfp4_fused",
    label="NVFP4",
    quant_method="nvfp4",
    block=nvfp4.BLOCK,
    scales=(
        Scale("_scale", nvfp4.E4M3, per_block=True),
        Scale("_scale_2", "F32", per_block=False),
    ),
    quantize=nvfp4.quantize,
    # 4.5 bits per expert weight where MXFP4 has 4.25: 615 GiB for Ergo, 0.30 of its BF16.
    output_ratio=0.32,
)

FORMATS: dict[str, WeightFormat] = {
    weight_format.scheme: weight_format for weight_format in (MXFP4, NVFP4)
}
