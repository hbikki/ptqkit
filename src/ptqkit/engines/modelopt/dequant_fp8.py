"""Dequantize a block-FP8 Hugging Face checkpoint to BF16.

A block-FP8 weight is stored as `weight` (F8_E4M3) and `weight_scale_inv` (F32, one value per 128x128 block:
shape [ceil(out/128), ceil(in/128)]).

    w_bf16 = bf16(fp8.float() * scale_inv expanded to 128x128 blocks, cropped to the weight shape)

With power-of-two scales this is exact; otherwise each value is rounded once to BF16 (round to nearest) and the
tensor is counted as inexact. Tensors that are not FP8 are copied unchanged. A scale stored in another shard than
its weight is found through the index.

Writes one output shard per input shard, config.json without quantization_config,
model.safetensors.index.json, _SHA256SUMS and, last, _dequant_report.json.

usage: python -m ptqkit.engines.modelopt.dequant_fp8 <in_dir> <out_dir> [--ref-index <index.json>] [--workers N]

Needs torch and safetensors. Run as a child process by the ModelOpt engine; prints its progress.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any, NamedTuple, cast

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
CONFIG = "config.json"
SUMS = "_SHA256SUMS"
REPORT = "_dequant_report.json"
SCALE_SUFFIX = "_scale_inv"
SCALE_TENSOR_ENDING = "weight_scale_inv"
BLOCK = (128, 128)
_HASH_CHUNK = 1 << 24
_PROGRESS_EVERY = 20  # shards between progress lines
_DEFAULT_WORKERS = 24


class ShardResult(NamedTuple):
    """What converting one shard produced."""

    name: str
    weight_map: dict[str, str]  # tensor -> this shard
    nbytes: int
    fp8_tensors: int
    inexact_tensors: int
    sha256: str


def dequantize(
    weight: torch.Tensor, scale_inv: torch.Tensor, block: tuple[int, int] = BLOCK
) -> tuple[torch.Tensor, bool]:
    """(the BF16 weight, whether BF16 holds it exactly)."""
    expanded = scale_inv.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
    exact_value = weight.float() * expanded[: weight.shape[0], : weight.shape[1]]
    rounded = exact_value.to(torch.bfloat16)
    return rounded, bool(torch.equal(rounded.float(), exact_value))


def _scale_of(shard: Any, src: str, weight: str, elsewhere: dict[str, str]) -> torch.Tensor:
    """The scale_inv tensor of `weight`: in the weight's shard, or in the shard the index names for it."""
    scale = weight + SCALE_SUFFIX
    if scale not in elsewhere:
        return cast("torch.Tensor", shard.get_tensor(scale))
    with safe_open(os.path.join(src, elsewhere[scale]), "pt") as other:
        return cast("torch.Tensor", other.get_tensor(scale))


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_shard(job: tuple[str, str, str, dict[str, str]]) -> ShardResult:
    """One shard: FP8 weights dequantized, their scales dropped, everything else as it is."""
    src, dst, name, elsewhere = job
    out: dict[str, torch.Tensor] = {}
    fp8_tensors = inexact = 0
    with safe_open(os.path.join(src, name), "pt") as shard:
        metadata = shard.metadata() or {"format": "pt"}
        for key in list(shard.keys()):
            if key.endswith(SCALE_TENSOR_ENDING):
                continue
            tensor = shard.get_tensor(key)
            if tensor.dtype == torch.float8_e4m3fn:
                scale_inv = _scale_of(shard, src, key, elsewhere).float()
                out[key], exact = dequantize(tensor, scale_inv)
                fp8_tensors += 1
                inexact += not exact
            else:
                out[key] = tensor
    path = os.path.join(dst, name)
    save_file(out, path, metadata=metadata)
    nbytes = sum(tensor.numel() * tensor.element_size() for tensor in out.values())
    return ShardResult(name, dict.fromkeys(out, name), nbytes, fp8_tensors, inexact, _sha256(path))


def _scales_in_other_shards(weight_map: dict[str, str]) -> dict[str, str]:
    """Sharding does not promise to keep a weight and its scale together: {scale: its shard} where it did not."""
    return {
        name: shard
        for name, shard in weight_map.items()
        if name.endswith(SCALE_TENSOR_ENDING)
        and weight_map.get(name[: -len(SCALE_SUFFIX)]) not in (None, shard)
    }


def _copy_other_files(src: str, dst: str) -> None:
    for name in os.listdir(src):
        is_checkpoint_file = name.endswith(".safetensors") or name in (INDEX, CONFIG)
        if (
            not is_checkpoint_file
            and not name.startswith("_")
            and os.path.isfile(os.path.join(src, name))
        ):
            shutil.copy2(os.path.join(src, name), os.path.join(dst, name))


def dequantize_checkpoint(
    src: str, dst: str, workers: int = _DEFAULT_WORKERS, reference_index: str | None = None
) -> dict[str, int]:
    """Write the BF16 form of the block-FP8 checkpoint `src` into `dst`. Returns the report it also writes."""
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(src, INDEX)) as file:
        source_map = json.load(file)["weight_map"]
    shards = sorted(set(source_map.values()))
    elsewhere = _scales_in_other_shards(source_map)

    weight_map: dict[str, str] = {}
    total = fp8_tensors = inexact = 0
    sums = []
    jobs = [(src, dst, shard, elsewhere) for shard in shards]
    # One torch thread per worker: the workers already use every CPU.
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for done, result in enumerate(pool.map(convert_shard, jobs, chunksize=1)):
            weight_map.update(result.weight_map)
            total += result.nbytes
            fp8_tensors += result.fp8_tensors
            inexact += result.inexact_tensors
            sums.append(f"{result.sha256}  {result.name}")
            if done % _PROGRESS_EVERY == 0:
                print(
                    f"{done + 1}/{len(shards)} shards, fp8 dequantized so far {fp8_tensors}, "
                    f"inexact {inexact}",
                    flush=True,
                )

    if reference_index:
        with open(reference_index) as file:
            reference = set(json.load(file)["weight_map"])
        if set(weight_map) != reference:
            sys.exit(
                f"FAILED: tensor set differs from reference: only ours "
                f"{len(set(weight_map) - reference)}, only ref {len(reference - set(weight_map))}"
            )

    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    with open(os.path.join(dst, INDEX), "w") as file:
        json.dump(index, file, indent=2)
    with open(os.path.join(src, CONFIG)) as file:
        checkpoint_config = json.load(file)
    checkpoint_config.pop("quantization_config", None)
    with open(os.path.join(dst, CONFIG), "w") as file:
        json.dump(checkpoint_config, file, indent=2)
    _copy_other_files(src, dst)

    sums.extend(
        f"{_sha256(os.path.join(dst, name))}  {name}"
        for name in sorted(os.listdir(dst))
        if not name.endswith(".safetensors") and os.path.isfile(os.path.join(dst, name))
    )
    with open(os.path.join(dst, SUMS), "w") as file:
        file.write("\n".join(sorted(sums, key=lambda line: line.split()[1])) + "\n")

    report = {
        "tensors": len(weight_map),
        "fp8_dequantized": fp8_tensors,
        "inexact_bf16": inexact,
        "bytes": total,
        "shards": len(shards),
    }
    with open(os.path.join(dst, REPORT), "w") as file:  # last: its presence means `dst` is complete
        json.dump(report, file, indent=1)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Run from the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("src", help="the block-FP8 checkpoint directory")
    parser.add_argument("dst", help="where the BF16 checkpoint is written")
    parser.add_argument("--ref-index", help="an index file whose tensor names the result must have")
    parser.add_argument("--workers", type=int, default=_DEFAULT_WORKERS)
    args = parser.parse_args(argv)
    report = dequantize_checkpoint(args.src, args.dst, args.workers, args.ref_index)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
