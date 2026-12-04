"""Fix a ModelOpt export so SGLang serves it, then check that the recipe did what it should.

Driven by the model config; the steps are the ones that make a GLM-5.2 / GLM-5.3 export servable:

1. Carry over source tensors the export lacks (`carry` prefixes: GLM's MTP layer, which transformers never
   builds). Copied byte for byte into extra shards; the index is updated.
2. config.json: every key the source defines keeps the source value (transformers re-serializes GLM's head_dim as
   64; the source has 192). quantization_config and keys only in the export are kept.
3. Copy tokenizer, chat template and generation config from the source if the export lacks them; remove files
   hf_ptq copied from the source that describe the source (`_SHA256SUMS`, `_dequant_report.json`).
4. Add "<carried layer>*" to the exclude lists: ModelOpt lists the carried layer per sub-module, but SGLang asks
   about the fused MoE prefix, which none of those match, so it would allocate FP4 parameters for BF16 experts.
   MIXED_PRECISION exports also get the quantized_layers entries SGLang resolves by prefix: one per fused expert
   container, and one per packed module (GLM: gate_up_proj), with packed_modules_mapping.
5. Checks: KV-cache algorithm; no k_scale / v_scale tensors (calibrated KV scales make SGLang decode garbage);
   the NVFP4 modules are exactly the recipe's NVFP4 groups and the FP8 modules exactly its FP8 groups;
   quant_algo; every input_scale is 1.0 (uncalibrated recipe) or finite, positive and not 1.0 (calibrated).

The report this returns is also what `tests/legacy/postprocess_legacy.py` (the reference script) writes, key
for key; tests compare the two.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ptqkit.checkpoint import Checkpoint, Writer
from ptqkit.checkpoint.layout import CONFIG, INDEX
from ptqkit.engines.modelopt import block_fp8
from ptqkit.storage import Store

if TYPE_CHECKING:
    from ptqkit.config import Model, Recipe

QUANT_CONFIG = "hf_quant_config.json"
MIXED_PRECISION = "MIXED_PRECISION"
NVFP4 = "nvfp4"
FP8 = "fp8"
FP8_BLOCK = "fp8_block"

_AUXILIARY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
)
_CONFIG_KEYS_OF_THE_EXPORT = ("quantization_config", "transformers_version")
_CARRIED_SHARD_BYTES = 5 * 2**30
_COPY_CHUNK = 64 * 2**20
_KV_SCALE = re.compile(r"\.(k_scale|v_scale|kv_scale)$")
_EXPERT_INDEX_GROUP = "E"  # the placeholder of a group's name pattern that numbers the experts
_SCALE_2_SUFFIX = ".weight_scale_2"
_SCALE_SUFFIX = ".weight_scale"
_INPUT_SCALE_SUFFIX = ".input_scale"

Report = dict[str, Any]


def _read_json(path: str) -> Any:
    with open(path) as file:
        return json.load(file)


def _write_json(path: str, data: Any, indent: int) -> None:
    with open(path, "w") as file:
        json.dump(data, file, indent=indent)


# ---- 1. carry over what the export lacks -------------------------------------------------------


def _load_index(export_dir: str, export: Checkpoint) -> dict[str, Any]:
    path = os.path.join(export_dir, INDEX)
    if os.path.exists(path):
        index: dict[str, Any] = _read_json(path)
        return index
    return {"metadata": {}, "weight_map": dict(export.weight_map)}


def _batches(
    source: Checkpoint, names_by_shard: Mapping[str, Sequence[str]]
) -> Iterator[list[str]]:
    """Tensor names in source order, cut into batches of about one shard's size."""
    batch: list[str] = []
    size = 0
    for _, names in sorted(names_by_shard.items()):
        for name in names:
            batch.append(name)
            size += source.meta(name).nbytes
            if size >= _CARRIED_SHARD_BYTES:
                yield batch
                batch, size = [], 0
    if batch:
        yield batch


def _write_carried_shard(source: Checkpoint, path: str, names: Sequence[str]) -> None:
    entries = [(name, source.meta(name).dtype, source.meta(name).shape) for name in names]
    with Writer(path, entries, metadata={"format": "pt"}) as writer:
        for name in names:
            total = source.meta(name).nbytes
            for offset in range(0, total, _COPY_CHUNK):
                writer.write(name, source.raw(name, offset, min(_COPY_CHUNK, total - offset)))


def carry_missing(
    source: Checkpoint,
    export_dir: str,
    index: dict[str, Any],
    prefixes: Sequence[str],
    report: Report,
) -> None:
    """Copy the source tensors the export lacks into extra shards, and write the updated index."""
    missing = sorted(set(source.weight_map) - set(index["weight_map"]))
    # The export keeps the source's tensor names (quantized in place), so a missing name was dropped,
    # not renamed.
    report["unexpected_missing"] = [
        name for name in missing if not any(name.startswith(prefix) for prefix in prefixes)
    ]
    if not missing:
        return
    names_by_shard: dict[str, list[str]] = {}
    for name in missing:
        names_by_shard.setdefault(source.weight_map[name], []).append(name)
    for number, names in enumerate(_batches(source, names_by_shard), start=1):
        shard = f"model-carried-{number:05d}.safetensors"
        _write_carried_shard(source, os.path.join(export_dir, shard), names)
        for name in names:
            index["weight_map"][name] = shard
            report["carried"] += 1
            report["carried_bytes"] += source.meta(name).nbytes
    metadata = index.setdefault("metadata", {})
    if "total_size" in metadata:
        metadata["total_size"] += report["carried_bytes"]
    else:  # single-file export: no index yet, so count every tensor's bytes
        export_now = Checkpoint(Store(), export_dir)
        metadata["total_size"] = sum(header.nbytes for header in export_now.all_meta().values())
    _write_json(os.path.join(export_dir, INDEX), index, indent=2)


# ---- 2 and 3. config.json and the files around the weights -------------------------------------


def _restore_source_config(src_dir: str, export_config: dict[str, Any], report: Report) -> None:
    """Every key the source defines gets the source's value back."""
    for key, value in _read_json(os.path.join(src_dir, CONFIG)).items():
        if key not in _CONFIG_KEYS_OF_THE_EXPORT and export_config.get(key) != value:
            report["config_changes"][key] = [export_config.get(key), value]
            export_config[key] = value


def _sync_auxiliary_files(src_dir: str, export_dir: str, report: Report) -> None:
    for name in _AUXILIARY_FILES:
        source, destination = os.path.join(src_dir, name), os.path.join(export_dir, name)
        if os.path.exists(source) and not os.path.exists(destination):
            shutil.copy2(source, destination)
            report["aux_copied"].append(name)
    for name in sorted(os.listdir(export_dir)):  # files that describe the source, not the export
        if name.startswith("_") and os.path.isfile(os.path.join(src_dir, name)):
            os.remove(os.path.join(export_dir, name))
            report["removed"].append(name)


# ---- 4. the names SGLang looks up --------------------------------------------------------------


def _add_carried_patterns(
    quantization: dict[str, Any],
    quantization_config: dict[str, Any],
    prefixes: Sequence[str],
    patterns: Sequence[str],
    report: Report,
) -> None:
    """Where an exclude list names a carried layer per sub-module, add the layer's wildcard pattern."""
    exclude_lists = (
        (quantization, "exclude_modules"),
        (quantization_config, "ignore"),
        (quantization_config, "exclude_modules"),
    )
    for prefix, pattern in zip(prefixes, patterns, strict=True):
        for holder, key in exclude_lists:
            excluded = holder.get(key)
            if (
                isinstance(excluded, list)
                and any(entry.startswith(prefix) for entry in excluded)
                and pattern not in excluded
            ):
                excluded.append(pattern)
                report["added_exclude"].append(f"{key}:{pattern}")


def _fused_prefix(pattern: re.Pattern[str], name: str) -> str | None:
    """The fused container of an expert module: its name up to the expert index."""
    match = pattern.match(name)
    if match and _EXPERT_INDEX_GROUP in pattern.groupindex:
        return name[: match.start(_EXPERT_INDEX_GROUP) - 1]
    return None


def _packed_names(model: Model, names: Sequence[str]) -> set[str]:
    """The packed (fused) module names whose parts are all in `names`."""
    packed = set()
    for packed_name, parts in model.packed_modules.items():
        first = "." + parts[0]
        for name in names:
            if name.endswith(first):
                base = name[: -len(first)]
                if all(f"{base}.{part}" in names for part in parts[1:]):
                    packed.add(f"{base}.{packed_name}")
    return packed


def _prefix_entries(
    layers: Mapping[str, Any], model: Model, expert_patterns: Sequence[re.Pattern[str]]
) -> dict[str, Any]:
    """The quantized_layers entries `layers` lacks: one per fused expert container and per packed module."""
    added: dict[str, Any] = {}
    for name, settings in layers.items():
        fused = next(
            (prefix for rx in expert_patterns if (prefix := _fused_prefix(rx, name))), None
        )
        if fused and fused not in layers:
            added.setdefault(fused, dict(settings))
        for packed_name, parts in model.packed_modules.items():
            first = "." + parts[0]
            if not name.endswith(first) or fused:
                continue
            base = name[: -len(first)]
            others = [layers.get(f"{base}.{part}") for part in parts[1:]]
            same_algo = all(
                other and other.get("quant_algo") == settings.get("quant_algo") for other in others
            )
            if same_algo and f"{base}.{packed_name}" not in layers:
                added[f"{base}.{packed_name}"] = dict(settings)
    return added


def _add_prefix_entries(
    quantization: dict[str, Any],
    quantization_config: dict[str, Any],
    model: Model,
    recipe: Recipe,
    report: Report,
) -> None:
    """MIXED_PRECISION: the quantized_layers entries SGLang resolves by prefix, as in nvidia/GLM-5.3-NVFP4."""
    expert_patterns = [model.pattern(group) for group in recipe.groups(NVFP4)]
    report["added_quantized_layers"] = 0
    for layers in (
        quantization.get("quantized_layers"),
        quantization_config.get("quantized_layers"),
    ):
        if not isinstance(layers, dict):
            continue
        added = _prefix_entries(layers, model, expert_patterns)
        layers.update(added)
        report["added_quantized_layers"] = max(report["added_quantized_layers"], len(added))


def _declare_packed_modules(
    quantization: dict[str, Any],
    quantization_config: dict[str, Any],
    model: Model,
    patterns: Sequence[str],
    report: Report,
) -> None:
    """MIXED_PRECISION: packed_modules_mapping, the carried layers' patterns, and packed group targets."""
    # The same in hf_quant_config.json and in config.json's quantization_config, as NVIDIA's release has them.
    for holder, key in ((quantization, "exclude_modules"), (quantization_config, "ignore")):
        if model.packed_modules:
            holder.setdefault(
                "packed_modules_mapping",
                {name: list(parts) for name, parts in model.packed_modules.items()},
            )
        for pattern in patterns:
            if pattern not in (holder.get(key) or []):
                holder[key] = (holder.get(key) or []) + [pattern]
                report["added_exclude"].append(f"{key}:{pattern}")
    # Group targets: the packed (fused) module names too.
    for group in (quantization_config.get("config_groups") or {}).values():
        targets = group.get("targets") or []
        group["targets"] = sorted(set(targets) | _packed_names(model, targets))


# ---- 5. checks ---------------------------------------------------------------------------------


def _check_quantized_layers(
    quantization: Mapping[str, Any],
    model: Model,
    recipe: Recipe,
    nvfp4_modules: Sequence[str],
    fp8_modules: Sequence[str],
) -> str | None:
    """MIXED_PRECISION: are the entries SGLang looks up there, with the right algorithm?"""
    layers = quantization.get("quantized_layers") or {}
    algo = {name: str(settings.get("quant_algo")).upper() for name, settings in layers.items()}
    expert_patterns = [model.pattern(group) for group in recipe.groups(NVFP4)]
    fused = dict.fromkeys(
        prefix
        for module in nvfp4_modules
        for rx in expert_patterns
        if (prefix := _fused_prefix(rx, module))
    )
    wrong = [name for name in fused if algo.get(name) != "NVFP4"]
    packed = [
        module[: -len("." + parts[0])] + "." + packed_name
        for packed_name, parts in model.packed_modules.items()
        for module in fp8_modules
        if module.endswith("." + parts[0])
    ]
    wrong += [name for name in [*fp8_modules, *packed] if algo.get(name) != "FP8"]
    if wrong:
        return (
            f"{len(wrong)} quantized_layers entries SGLang looks up are missing or wrong, "
            f"e.g. {wrong[0]}"
        )
    return None


def _check_block_fp8(
    export: Checkpoint, quantization: Mapping[str, Any], modules: Sequence[str]
) -> list[str]:
    """Block-FP8 modules: are they E4M3 with block scales and a quantized_layers entry, and only they?"""
    tensors = export.weight_map
    layers = quantization.get("quantized_layers") or {}
    scale_suffix = ".weight" + block_fp8.SCALE_SUFFIX
    wrong = []
    for module in modules:
        weight, scale = module + ".weight", module + scale_suffix
        declared = str((layers.get(module) or {}).get("quant_algo")).upper()
        stored_right = (
            weight in tensors
            and scale in tensors
            and export.meta(weight).dtype == block_fp8.E4M3
            and export.meta(scale).shape == block_fp8.scale_shape(export.meta(weight).shape)
        )
        if not stored_right or declared != block_fp8.QUANT_ALGO:
            wrong.append(module)
    wanted = set(modules)
    stray = [
        name
        for name in tensors
        if name.endswith(scale_suffix) and name[: -len(scale_suffix)] not in wanted
    ]
    fails = []
    if wrong:
        fails.append(
            f"{len(wrong)} of {len(modules)} block-FP8 modules are not stored as E4M3 with block "
            f"scales, or not listed as {block_fp8.QUANT_ALGO}, e.g. {wrong[0]}"
        )
    if stray:
        fails.append(
            f"{len(stray)} block-scale tensors outside the recipe's groups, e.g. {stray[0]}"
        )
    return fails


def _check_input_scales(
    export: Checkpoint, modules: Sequence[str], calibrated: bool
) -> tuple[dict[str, Any], list[str]]:
    """The activation scales of the quantized modules: (how many, how many are 1.0, the median), what is wrong."""
    tensors = export.weight_map
    fails = []
    input_scales = []
    for module in modules:
        if module + _INPUT_SCALE_SUFFIX not in tensors:
            fails.append(f"no input_scale for {module}")
            break
        input_scales.append(export.scalar(module + _INPUT_SCALE_SUFFIX))
    ones = sum(value == 1.0 for value in input_scales)
    unusable = sum(not (math.isfinite(value) and value > 0) for value in input_scales)
    if not calibrated and ones != len(input_scales):
        fails.append(
            f"uncalibrated recipe, but {len(input_scales) - ones} input_scale values are not 1.0"
        )
    if calibrated and (ones or unusable):
        fails.append(
            f"calibrated recipe, but {ones} input_scale values are 1.0 and {unusable} are not "
            f"finite and > 0"
        )
    input_scales.sort()
    stats = {
        "n": len(input_scales),
        "ones": ones,
        "p50": input_scales[len(input_scales) // 2] if input_scales else None,
    }
    return stats, fails


def check(
    export: Checkpoint,
    quantization: Mapping[str, Any],
    model: Model,
    recipe: Recipe,
    checkpoint_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Did the recipe do what it should? The facts checked, and under "fails" what is wrong."""
    fails = []
    kv_cache_algo = quantization.get("kv_cache_quant_algo")
    if model.kv_cache and kv_cache_algo != model.kv_cache:
        fails.append(f"kv_cache_quant_algo {kv_cache_algo}")
    tensors = export.weight_map
    kv_scales = [name for name in tensors if _KV_SCALE.search(name)]
    if kv_scales:
        fails.append(f"{len(kv_scales)} KV-cache scale tensors, e.g. {kv_scales[0]}")
    quant_algo = quantization.get("quant_algo")
    if quant_algo != recipe.quant_algo:
        fails.append(f"quant_algo {quant_algo}, want {recipe.quant_algo}")

    want_nvfp4 = model.members(recipe, NVFP4, checkpoint_config)
    want_fp8 = model.members(recipe, FP8, checkpoint_config)
    # An NVFP4 module has a weight_scale_2; an FP8 module has a weight_scale but no weight_scale_2.
    nvfp4 = sorted(
        name[: -len(_SCALE_2_SUFFIX)] for name in tensors if name.endswith(_SCALE_2_SUFFIX)
    )
    fp8 = sorted(
        name[: -len(_SCALE_SUFFIX)]
        for name in tensors
        if name.endswith(_SCALE_SUFFIX) and name + "_2" not in tensors
    )
    in_scope = set(want_nvfp4)
    off_scope = [module for module in nvfp4 if module not in in_scope]
    if len(nvfp4) != len(want_nvfp4) or off_scope:
        fails.append(
            f"{len(nvfp4)} NVFP4 modules (want {len(want_nvfp4)}), "
            f"{len(off_scope)} outside the recipe's groups"
        )
    if fp8 != sorted(want_fp8):
        fails.append(f"FP8 modules {fp8[:4]}... ({len(fp8)}), want the recipe's {len(want_fp8)}")
    if recipe.quant_algo == MIXED_PRECISION:
        problem = _check_quantized_layers(quantization, model, recipe, want_nvfp4, want_fp8)
        if problem:
            fails.append(problem)
    want_block = model.members(recipe, FP8_BLOCK, checkpoint_config)
    fails += _check_block_fp8(export, quantization, want_block)

    input_scale, scale_fails = _check_input_scales(export, nvfp4 + fp8, recipe.calibrated)
    fails += scale_fails
    checks = {
        "quant_algo": quant_algo,
        "nvfp4_modules": len(nvfp4),
        "fp8_modules": len(fp8),
        "kv_scale_tensors": len(kv_scales),
        "input_scale": input_scale,
        "fails": fails,
    }
    if want_block:  # only where a recipe asks for it, so other reports stay as they were
        checks["fp8_block_modules"] = len(want_block)
    return checks


# ---- all of it ---------------------------------------------------------------------------------


def run(
    src_dir: str,
    export_dir: str,
    model: Model,
    recipe: Recipe,
    checkpoint_config: Mapping[str, Any],
    *,
    check_only: bool = False,
) -> Report:
    """Apply the fixes (unless check_only) and run the checks.

    The report's ["checks"]["fails"] lists what is wrong; it is empty for a good export.
    """
    store = Store()
    quant_config_path = os.path.join(export_dir, QUANT_CONFIG)
    if check_only:
        quantization = _read_json(quant_config_path)["quantization"]
        export = Checkpoint(store, export_dir)
        return {"checks": check(export, quantization, model, recipe, checkpoint_config)}

    report: Report = {
        "carried": 0,
        "carried_bytes": 0,
        "config_changes": {},
        "aux_copied": [],
        "removed": [],
        "added_exclude": [],
    }
    prefixes = model.carry_prefixes(checkpoint_config)
    patterns = [prefix.rstrip(".") + "*" for prefix in prefixes]

    source, export = Checkpoint(store, src_dir), Checkpoint(store, export_dir)
    carry_missing(source, export_dir, _load_index(export_dir, export), prefixes, report)

    config_path = os.path.join(export_dir, CONFIG)
    export_config = _read_json(config_path)
    _restore_source_config(src_dir, export_config, report)
    _sync_auxiliary_files(src_dir, export_dir, report)

    quant_config = _read_json(quant_config_path)
    quantization = quant_config["quantization"]
    quantization_config = export_config.get("quantization_config", {})
    _add_carried_patterns(quantization, quantization_config, prefixes, patterns, report)
    if quantization.get("quant_algo") == MIXED_PRECISION:
        _add_prefix_entries(quantization, quantization_config, model, recipe, report)
        _declare_packed_modules(quantization, quantization_config, model, patterns, report)
    _write_json(config_path, export_config, indent=2)
    _write_json(quant_config_path, quant_config, indent=4)

    # A new Checkpoint: the carried shards and the index were written after `export` was opened.
    exported = Checkpoint(store, export_dir)
    report["checks"] = check(exported, quantization, model, recipe, checkpoint_config)
    if report["unexpected_missing"]:
        report["checks"]["fails"].append(
            f"{len(report['unexpected_missing'])} source tensors outside the carried layers are "
            f"missing from the export"
        )
    return report
