"""Build an experts-only NVFP4 checkpoint from an uncalibrated and a calibrated export, without calibrating again.

Every GLM recipe quantizes the routed-expert weights the same way from the same BF16, so their exports hold
byte-identical expert weight / weight_scale / weight_scale_2 tensors; they differ only in input_scale. And
ModelOpt calibrates with the quantizers off, so an expert's activation range does not depend on what else the
recipe quantizes. Hence the uncalibrated export (`base`) with its expert input_scale tensors taken from a
calibrated one (`scales`) is what an experts-only recipe calibrated on that export's data would write. GLM's
`derived` recipe is this, from the outputs of its `uncalibrated` and `mixed` recipes.

Checked here, exit 1 on failure: the two exports have the same expert tensor set, and every expert weight tensor
is byte-identical between them. (The `uncalibrated` output patched with the scales of the `calibrated` output
reproduces the `calibrated` output exactly.)

usage: python -m ptqkit.engines.modelopt.derive_scales --base <uncalibrated dir> --scales <calibrated dir>
                                                       --out <dir>
                                                       [--expert-regex <regex>]

Needs torch and safetensors. Run as a child process by the ModelOpt engine; prints its result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
REPORT = "_derive_report.json"
INPUT_SCALE_SUFFIX = ".input_scale"
# Only the files that describe the checkpoint itself are copied; the base's reports and checksums describe it.
KEEP = frozenset(
    {
        "config.json",
        "hf_quant_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        INDEX,
        "LICENSE",
        "README.md",
    }
)
# GLM-5.x; --expert-regex overrides it for another model.
DEFAULT_EXPERT_REGEX = r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj\."


def _digest(tensor: torch.Tensor) -> bytes:
    return hashlib.sha256(tensor.contiguous().view(-1).view(torch.uint8).numpy()).digest()


def _weight_map(directory: str) -> dict[str, str]:
    """tensor -> shard, from the index or, for a single-file export, from the shard headers."""
    path = os.path.join(directory, INDEX)
    if os.path.exists(path):
        with open(path) as file:
            weight_map: dict[str, str] = json.load(file)["weight_map"]
        return weight_map
    weight_map = {}
    for name in sorted(n for n in os.listdir(directory) if n.endswith(".safetensors")):
        with safe_open(os.path.join(directory, name), "pt") as shard:
            weight_map.update(dict.fromkeys(shard.keys(), name))
    return weight_map


def _read_scales_export(
    directory: str, weight_map: dict[str, str], experts: Sequence[str]
) -> tuple[dict[str, torch.Tensor], dict[str, bytes]]:
    """(the replacement input_scale tensors, the hash of every other expert tensor) of the calibrated export."""
    replacements: dict[str, torch.Tensor] = {}
    hashes: dict[str, bytes] = {}
    names_by_shard: dict[str, list[str]] = {}
    for name in experts:
        names_by_shard.setdefault(weight_map[name], []).append(name)
    for shard_name, names in sorted(names_by_shard.items()):
        with safe_open(os.path.join(directory, shard_name), "pt") as shard:
            for name in names:
                tensor = shard.get_tensor(name)
                if name.endswith(INPUT_SCALE_SUFFIX):
                    replacements[name] = tensor.clone()
                else:
                    hashes[name] = _digest(tensor)
    return replacements, hashes


def derive(base_dir: str, scales_dir: str, out_dir: str, expert_regex: str) -> dict[str, int]:
    """Write `base_dir`'s checkpoint into `out_dir` with the expert input_scale tensors of `scales_dir`.

    Exits with a message if the two exports do not hold the same expert weights.
    """
    expert = re.compile(expert_regex)
    base_map, scales_map = _weight_map(base_dir), _weight_map(scales_dir)
    experts = sorted(name for name in base_map if expert.match(name))
    scales_experts = sorted(name for name in scales_map if expert.match(name))
    if experts != scales_experts:
        sys.exit(
            f"FAILED: expert tensor sets differ ({len(experts)} in base, "
            f"{len(scales_experts)} in scales)"
        )
    replacements, scales_hashes = _read_scales_export(scales_dir, scales_map, experts)

    os.makedirs(out_dir, exist_ok=True)
    replaced = compared = 0
    mismatched = []
    for shard_name in sorted(set(base_map.values())):
        with safe_open(os.path.join(base_dir, shard_name), "pt") as shard:
            metadata = shard.metadata() or {"format": "pt"}
            tensors = {}
            for name in shard.keys():  # noqa: SIM118  a safetensors handle is not iterable
                tensor = shard.get_tensor(name)
                if name in replacements:
                    replacement = replacements[name]
                    if replacement.dtype != tensor.dtype or replacement.shape != tensor.shape:
                        sys.exit(
                            f"FAILED: {name} is {tensor.dtype} {list(tensor.shape)} in base, "
                            f"{replacement.dtype} in scales"
                        )
                    tensor = replacement
                    replaced += 1
                elif name in scales_hashes:
                    compared += 1
                    if _digest(tensor) != scales_hashes[name]:
                        mismatched.append(name)
                tensors[name] = tensor
        save_file(tensors, os.path.join(out_dir, shard_name), metadata=metadata)
    if mismatched:
        sys.exit(
            f"FAILED: {len(mismatched)} expert weight tensors differ between base and scales, "
            f"e.g. {mismatched[0]}"
        )

    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        if os.path.isfile(path) and (name in KEEP or name.startswith("tokenizer")):
            shutil.copy2(path, os.path.join(out_dir, name))
    report = {"replaced_input_scales": replaced, "expert_weight_tensors_identical": compared}
    with open(os.path.join(out_dir, REPORT), "w") as file:
        json.dump(report, file, indent=1)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Run from the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--base", required=True, help="the finished output whose weights are kept")
    parser.add_argument(
        "--scales", required=True, help="the finished output whose scales are taken"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--expert-regex",
        default=DEFAULT_EXPERT_REGEX,
        help="matches the tensors of the quantized expert modules",
    )
    args = parser.parse_args(argv)
    print(json.dumps(derive(args.base, args.scales, args.out, args.expert_regex)))


if __name__ == "__main__":
    main()
