"""Block FP8 for dense linears: E4M3 weights with one float32 scale per 128x128 block of the weight matrix.

A finished MIXED_PRECISION export keeps its dense linears (attention projections, shared experts) in BF16. A
server can run them as FP8 GEMMs if it quantizes them when it loads the checkpoint. This module does that
quantization ahead of time, for the modules a recipe names: the checkpoint then holds

    <module>.weight             F8_E4M3 [out, in]
    <module>.weight_scale_inv   F32 [ceil(out / 128), ceil(in / 128)]      weight = stored value x scale

and lists the module in `quantized_layers` as FP8_PB_WO, ModelOpt's name for this layout, which SGLang's
MIXED_PRECISION loader reads. It is the layout of the block-FP8 Hugging Face exports of GLM, too. Activations
are not touched here: the server quantizes them as it runs.

The rule is the one SGLang applies when it converts such a layer at load (`--nvfp4-ckpt-fp8-dense-modules`), as
a GPU computes it, without the rounding of scales to powers of two that one of its kernels asks for:

  - A block's scale is max|w| / 448, computed as max|w| * float32(1 / 448). An all-zero block counts as 1e-12.
  - A weight is stored as E4M3(w / scale), rounded to nearest, ties to even.
  - A matrix whose sides are not multiples of 128 is treated as padded with zeros: its last blocks are partial.

numpy only. It works on the weights alone, so it needs no calibration and no model code.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Collection, Sequence
from typing import Any

import numpy as np

from ptqkit import checkpoint
from ptqkit.checkpoint.layout import (
    CONFIG,
    INDEX,
    PROVENANCE,
    REPORT_HTML,
    REPORT_JSON,
    REPORT_MARKDOWN,
    SHARD_SUFFIX,
)

BLOCK = 128  # rows and columns of a block
QUANT_ALGO = "FP8_PB_WO"  # what `quantized_layers` calls this layout
SCALE_SUFFIX = "_scale_inv"  # appended to the weight tensor's name
E4M3 = "F8_E4M3"
QUANT_CONFIG = "hf_quant_config.json"
MIXED_PRECISION = "MIXED_PRECISION"

_SOURCE_DTYPE = "BF16"
_E4M3_MAX = 448.0
# 1 / 448 in float32: a GPU multiplies by it where a CPU would divide by 448.
_SCALE_FACTOR = np.float32(1) / np.float32(_E4M3_MAX)
_SMALLEST_BLOCK_MAX = np.float32(1e-12)
_PARTIAL_SUFFIX = ".part"  # a shard being written; renamed when whole
# Records of the run that made the base output: the new output gets its own.
_RUN_RECORDS = frozenset(
    {PROVENANCE, REPORT_MARKDOWN, REPORT_HTML, REPORT_JSON, "_derive_report.json"}
)


def scale_shape(shape: Sequence[int]) -> list[int]:
    """The shape of the block scales of a weight of this shape."""
    n_out, n_in = shape
    return [-(-n_out // BLOCK), -(-n_in // BLOCK)]


def _per_weight(scales: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Block scales [blocks out, blocks in] -> one scale per weight, [out, in]."""
    n_out, n_in = shape
    return np.repeat(np.repeat(scales, BLOCK, 0), BLOCK, 1)[:n_out, :n_in]


def quantize(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 [out, in] -> (E4M3 bytes [out, in], float32 block scales [ceil(out/128), ceil(in/128)])."""
    weights = np.asarray(weights, np.float32)
    n_out, n_in = weights.shape
    blocks_out, blocks_in = scale_shape(weights.shape)
    padded = weights
    if (blocks_out * BLOCK, blocks_in * BLOCK) != weights.shape:
        padded = np.zeros((blocks_out * BLOCK, blocks_in * BLOCK), np.float32)
        padded[:n_out, :n_in] = weights
    block_max = np.abs(padded.reshape(blocks_out, BLOCK, blocks_in, BLOCK)).max((1, 3))
    scales = np.maximum(block_max, _SMALLEST_BLOCK_MAX) * _SCALE_FACTOR
    scaled = weights / _per_weight(scales, weights.shape)
    np.clip(scaled, -_E4M3_MAX, _E4M3_MAX, out=scaled)
    return checkpoint.e4m3_bits(scaled), scales


def dequantize(stored: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """(E4M3 bytes [out, in], block scales) -> float32 [out, in]."""
    weights: np.ndarray = checkpoint.f32(stored, E4M3) * _per_weight(scales, stored.shape)
    return weights


# ---- a checkpoint through the rule ---------------------------------------------------------------


def _convert_shard(src: str, dst: str, weights: Collection[str]) -> list[str]:
    """One shard with the tensors named in `weights` in block FP8. Returns the ones it held."""
    header = checkpoint.read_shard_header(src)
    order = sorted(header.tensors, key=lambda name: header.tensors[name]["data_offsets"][0])
    entries: list[tuple[str, str, Sequence[int]]] = []
    for name in order:
        entry = header.tensors[name]
        if name not in weights:
            entries.append((name, entry["dtype"], entry["shape"]))
            continue
        if entry["dtype"] != _SOURCE_DTYPE or len(entry["shape"]) != 2:
            raise ValueError(
                f"{name}: expected a {_SOURCE_DTYPE} matrix, got {entry['dtype']} {entry['shape']}"
            )
        entries.append((name, E4M3, entry["shape"]))
        entries.append((name + SCALE_SUFFIX, "F32", scale_shape(entry["shape"])))

    partial = dst + _PARTIAL_SUFFIX
    with (
        checkpoint.Writer(partial, entries, metadata=header.metadata) as out,
        open(src, "rb") as source,
    ):
        for name in order:
            entry = header.tensors[name]
            begin, end = entry["data_offsets"]
            if name not in weights:
                out.copy(name, source, header.data_start + begin, end - begin)
                continue
            bits = np.memmap(src, np.uint16, "r", header.data_start + begin, tuple(entry["shape"]))
            stored, scales = quantize(checkpoint.f32(np.asarray(bits), _SOURCE_DTYPE))
            del bits
            out.write(name, stored)
            out.write(name + SCALE_SUFFIX, scales)
    os.replace(partial, dst)
    return [name for name in order if name in weights]


def _link_or_copy(src: str, dst: str) -> None:
    """A shard that does not change: a second name for the same file where the file system allows it."""
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_index(base_dir: str, out_dir: str, shards: Sequence[str]) -> None:
    """The base's index, if it has one, with the scale tensors and the new total size."""
    path = os.path.join(base_dir, INDEX)
    if not os.path.isfile(path):
        return
    with open(path) as file:
        index = json.load(file)
    weight_map, total = {}, 0
    for shard in shards:
        tensors = checkpoint.read_shard_header(os.path.join(out_dir, shard)).tensors
        for name, entry in tensors.items():
            weight_map[name] = shard
            total += entry["data_offsets"][1] - entry["data_offsets"][0]
    index["weight_map"] = dict(sorted(weight_map.items()))
    index.setdefault("metadata", {})["total_size"] = total
    with open(os.path.join(out_dir, INDEX), "w") as file:
        json.dump(index, file, indent=2)


def _declare(base_dir: str, out_dir: str, modules: Sequence[str]) -> None:
    """List the modules as block FP8 in hf_quant_config.json and in config.json's quantization_config."""
    entry = {"quant_algo": QUANT_ALGO, "group_size": BLOCK}
    with open(os.path.join(base_dir, QUANT_CONFIG)) as file:
        quant_config = json.load(file)
    quantization = quant_config["quantization"]
    if quantization.get("quant_algo") != MIXED_PRECISION or not isinstance(
        quantization.get("quantized_layers"), dict
    ):
        raise ValueError(
            f"{base_dir}: block FP8 needs a {MIXED_PRECISION} export, which lists its quantized "
            f"layers one by one; this one is {quantization.get('quant_algo')}"
        )
    quantization["quantized_layers"].update({module: dict(entry) for module in modules})
    with open(os.path.join(out_dir, QUANT_CONFIG), "w") as file:
        json.dump(quant_config, file, indent=4)

    with open(os.path.join(base_dir, CONFIG)) as file:
        export_config = json.load(file)
    described = export_config.get("quantization_config") or {}
    if isinstance(described.get("quantized_layers"), dict):
        described["quantized_layers"].update({module: dict(entry) for module in modules})
    groups = described.get("config_groups")
    if isinstance(groups, dict):
        groups[f"group_{len(groups)}"] = {
            "weights": {"dynamic": False, "num_bits": 8, "type": "float", "group_size": BLOCK},
            "targets": sorted(modules),
        }
    with open(os.path.join(out_dir, CONFIG), "w") as file:
        json.dump(export_config, file, indent=2)


def convert(base_dir: str, out_dir: str, modules: Sequence[str]) -> dict[str, Any]:
    """The finished output in `base_dir`, with the weights of `modules` in block FP8, written to `out_dir`.

    Every other tensor is kept byte for byte: a shard without a module is not rewritten, only given a second
    name. The files around the weights are copied, the records of the base's run excepted. Returns counts
    for provenance.json.
    """
    os.makedirs(out_dir, exist_ok=True)
    weights = {module + ".weight" for module in modules}
    shards = sorted(name for name in os.listdir(base_dir) if name.endswith(SHARD_SUFFIX))
    converted: list[str] = []
    rewritten = 0
    for shard in shards:
        src, dst = os.path.join(base_dir, shard), os.path.join(out_dir, shard)
        if weights & set(checkpoint.read_shard_header(src).tensors):
            converted += _convert_shard(src, dst, weights)
            rewritten += 1
        else:
            _link_or_copy(src, dst)
    missing = sorted(weights - set(converted))
    if missing:
        raise ValueError(
            f"{len(missing)} weights to convert are not in {base_dir}, e.g. {missing[0]}"
        )
    _write_index(base_dir, out_dir, shards)
    for name in sorted(os.listdir(base_dir)):
        path = os.path.join(base_dir, name)
        is_written_here = name.endswith(SHARD_SUFFIX) or name in (INDEX, CONFIG, QUANT_CONFIG)
        if os.path.isfile(path) and not is_written_here and name not in _RUN_RECORDS:
            shutil.copy2(path, os.path.join(out_dir, name))
    _declare(base_dir, out_dir, modules)
    return {"block_fp8_modules": len(converted), "shards_rewritten": rewritten}
