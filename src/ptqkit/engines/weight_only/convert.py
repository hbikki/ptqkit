"""A checkpoint through a weight-only format, shard by shard, and the structure check of the result.

- An expert projection stored [experts, in, out] in BF16 becomes `<name>` [experts, out, in/2] uint8 (two FP4
  codes per byte) and the scale tensors of the format: see `formats`.
- Every other tensor is copied byte for byte, in the same shard and the same order.
- config.json gains quantization_config {"quant_method": <the format's>}; tokenizer, chat template and the
  other files of the checkpoint are copied.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Collection, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from ptqkit import checkpoint
from ptqkit.checkpoint import Checkpoint
from ptqkit.checkpoint.layout import CONFIG, INDEX, SHARD_SUFFIX
from ptqkit.engines.weight_only.formats import FORMATS, WeightFormat

log = logging.getLogger(__name__)

_SOURCE_DTYPE = "BF16"
_COPY_CHUNK = 64 * 2**20
_PARTIAL_SUFFIX = ".part"  # a shard being written; renamed when whole
_PROGRESS_EVERY = 8  # shards between progress lines
_MAX_FAILURES_REPORTED = 20


def _quantize_tensor(
    out: checkpoint.Writer, name: str, bits: np.ndarray, weight_format: WeightFormat
) -> None:
    """Write what the fused BF16 tensor `bits` [experts, in, out] becomes: its codes, then its scales."""
    scales = weight_format.tensors(name, bits.shape)[1:]
    values = [np.empty(shape, checkpoint.DTYPES[dtype][0]) for _, dtype, shape in scales]
    for expert in range(bits.shape[0]):  # one expert at a time bounds the memory
        weights = checkpoint.f32(np.asarray(bits[expert]), _SOURCE_DTYPE)
        # [out, in]
        packed, *of_expert = weight_format.quantize(np.ascontiguousarray(weights.T))
        out.write(name, packed)
        for array, value in zip(values, of_expert, strict=True):
            array[expert] = value
    for (scale_name, _, _), array in zip(scales, values, strict=True):
        out.write(scale_name, array)


def convert_shard(
    src: str, dst: str, experts: Collection[str], weight_format: WeightFormat
) -> dict[str, int]:
    """One source shard -> one output shard with the same tensors in the same order.

    Returns how many tensors were quantized and how many copied.
    """
    header = checkpoint.read_shard_header(src)
    order = sorted(header.tensors, key=lambda name: header.tensors[name]["data_offsets"][0])
    entries: list[tuple[str, str, Sequence[int]]] = []
    for name in order:
        entry = header.tensors[name]
        if name not in experts:
            entries.append((name, entry["dtype"], entry["shape"]))
            continue
        if (
            entry["dtype"] != _SOURCE_DTYPE
            or len(entry["shape"]) != 3
            or entry["shape"][1] % weight_format.block
        ):
            raise ValueError(
                f"{name}: expected {_SOURCE_DTYPE} [experts, in, out] with in a multiple of "
                f"{weight_format.block}, got {entry['dtype']} {entry['shape']}"
            )
        entries.extend(weight_format.tensors(name, entry["shape"]))

    partial = dst + _PARTIAL_SUFFIX
    stats = {"quantized": 0, "copied": 0}
    with (
        checkpoint.Writer(partial, entries, metadata=header.metadata) as out,
        open(src, "rb") as source,
    ):
        for name in order:
            entry = header.tensors[name]
            begin, end = entry["data_offsets"]
            if name not in experts:
                source.seek(header.data_start + begin)
                remaining = end - begin
                while remaining:
                    chunk = source.read(min(_COPY_CHUNK, remaining))
                    out.write(name, chunk)
                    remaining -= len(chunk)
                stats["copied"] += 1
                continue
            bits = np.memmap(src, np.uint16, "r", header.data_start + begin, tuple(entry["shape"]))
            _quantize_tensor(out, name, bits, weight_format)
            del bits
            stats["quantized"] += 1
    os.replace(partial, dst)
    return stats


def _convert_shard_job(job: tuple[str, str, frozenset[str], str]) -> tuple[str, dict[str, int]]:
    src, dst, experts, scheme = job
    return dst, convert_shard(src, dst, experts, FORMATS[scheme])


def _write_index(out_dir: str, shards: Sequence[str]) -> tuple[int, int]:
    """Write the output's index from its shard headers. Returns (tensors, bytes of tensor data)."""
    weight_map, total = {}, 0
    for shard in shards:
        tensors = checkpoint.read_shard_header(os.path.join(out_dir, shard)).tensors
        for name, entry in tensors.items():
            weight_map[name] = shard
            total += entry["data_offsets"][1] - entry["data_offsets"][0]
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    with open(os.path.join(out_dir, INDEX), "w") as file:
        json.dump(index, file, indent=2)
    return len(weight_map), total


def _write_config(src_dir: str, out_dir: str, quant_method: str) -> None:
    with open(os.path.join(src_dir, CONFIG)) as file:
        checkpoint_config = json.load(file)
    checkpoint_config["quantization_config"] = {"quant_method": quant_method}
    with open(os.path.join(out_dir, CONFIG), "w") as file:
        json.dump(checkpoint_config, file, indent=2)


def _copy_other_files(src_dir: str, out_dir: str) -> list[str]:
    """Tokenizer, chat template, generation config, license, model card. Returns the names copied."""
    copied = []
    for name in sorted(os.listdir(src_dir)):
        path = os.path.join(src_dir, name)
        is_checkpoint_file = name.endswith(SHARD_SUFFIX) or name in (INDEX, CONFIG)
        if os.path.isfile(path) and not is_checkpoint_file and not name.startswith(("_", ".")):
            shutil.copy2(path, os.path.join(out_dir, name))
            copied.append(name)
    return copied


def convert(
    src_dir: str, out_dir: str, experts: Sequence[str], weight_format: WeightFormat, workers: int
) -> dict[str, Any]:
    """Quantize the tensors named in `experts` into `weight_format`; copy everything else.

    An output shard that exists is kept, so an interrupted run continues. Returns counts for provenance.json.
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(src_dir, INDEX)) as file:
        source_map = json.load(file)["weight_map"]
    missing = sorted(set(experts) - set(source_map))
    if missing:
        raise ValueError(f"{len(missing)} expert tensors are not in the source, e.g. {missing[0]}")
    shards = sorted(set(source_map.values()))
    expert_set = frozenset(experts)
    jobs = [
        (
            os.path.join(src_dir, shard),
            os.path.join(out_dir, shard),
            expert_set,
            weight_format.scheme,
        )
        for shard in shards
        if not os.path.isfile(os.path.join(out_dir, shard))
    ]
    log.info(
        "%d shards, %d done already, %d workers", len(shards), len(shards) - len(jobs), workers
    )
    with ProcessPoolExecutor(workers) as pool:
        for done, (dst, stats) in enumerate(pool.map(_convert_shard_job, jobs), start=1):
            if done % _PROGRESS_EVERY == 0 or done == len(jobs):
                log.info(
                    "  %d/%d shards (%s: %d tensors quantized)",
                    done,
                    len(jobs),
                    os.path.basename(dst),
                    stats["quantized"],
                )
    tensors, total = _write_index(out_dir, shards)
    _write_config(src_dir, out_dir, weight_format.quant_method)
    copied = _copy_other_files(src_dir, out_dir)
    return {
        "shards": len(shards),
        "tensors": tensors,
        "bytes": total,
        "expert_tensors": len(experts),
        "files_copied": copied,
    }


def check_structure(
    output: Checkpoint, source: Checkpoint, experts: Collection[str], weight_format: WeightFormat
) -> list[str]:
    """Structure of an output against its source, from the headers. Returns what is wrong."""
    fails = []
    before, after = source.all_meta(), output.all_meta()
    expert_set = set(experts)
    written = set()  # the scale tensors
    for name in sorted(expert_set):
        for tensor, dtype, shape in weight_format.tensors(name, before[name].shape):
            want = (dtype, shape)
            if tensor not in after or (after[tensor].dtype, after[tensor].shape) != want:
                got = after[tensor][:2] if tensor in after else ("missing",)
                fails.append(f"{tensor}: want {want}, got {got}")
            written.add(tensor)
    kept = set(before) - expert_set
    wrong = [name for name in sorted(kept) if name not in after or after[name] != before[name]]
    if wrong:
        fails.append(
            f"{len(wrong)} tensors that should be unchanged are missing or differ in "
            f"dtype/shape/size, e.g. {wrong[0]}"
        )
    extra = sorted(set(after) - kept - written)
    if extra:
        fails.append(f"{len(extra)} tensors are not in the source, e.g. {extra[0]}")
    declared = (output.json(CONFIG).get("quantization_config") or {}).get("quant_method")
    if declared != weight_format.quant_method:
        fails.append(
            f"{CONFIG} quantization_config.quant_method is {declared}, "
            f"want {weight_format.quant_method}"
        )
    return fails[:_MAX_FAILURES_REPORTED]
