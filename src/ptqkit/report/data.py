"""The before/after report as data: what every group of tensors was and what it became.

Counts, shapes, dtypes and sizes come from the safetensors headers of both checkpoints, so they are exact and
cost no weight reads. Scale statistics read the scale tensors themselves (all of them locally, a sample
remotely; the report says which). The bit-wise section is the result of ptqkit.verification.

`build()` returns what report.json holds; the `markdown` and `html` modules render it.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ptqkit import checkpoint
from ptqkit.checkpoint import Checkpoint, TensorHeader
from ptqkit.config.model import UNMATCHED_ROLE
from ptqkit.config.schemes import SCHEMES
from ptqkit.storage import is_remote

if TYPE_CHECKING:
    from ptqkit.config import Model, Recipe

_UNITS = (("TiB", 2**40), ("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10))
_SCALAR_SCALES_SAMPLED = 256  # scale tensors read when a checkpoint is remote
_BLOCK_SCALES_SAMPLED = 4
_VALUES_READ_PER_TENSOR = 65536
_EXPONENT_DTYPE = "U8"  # MXFP4 block exponents: shown as a power of two
_E8M0_BIAS = 127
_NOT_CALIBRATED_NOTE = " (fixed at 1.0: not calibrated)"
_CARRIED = "unchanged (copied from the source: the framework does not build this layer)"

# Which scale tensors are sampled when a checkpoint is remote: the same ones every time.
_SAMPLING_SEED = 0

Report = dict[str, Any]


def kind(name: str) -> str:
    """A tensor name with its indices replaced: layers.N, experts.E, any other index #."""
    name = re.sub(r"(layers\.)\d+", r"\1N", name)
    name = re.sub(r"(experts\.)\d+", r"\1E", name)
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)


def size(nbytes: float) -> str:
    """A byte count for people: '1.4 TiB'."""
    for unit, divisor in _UNITS:
        if nbytes >= divisor:
            return f"{nbytes / divisor:,.1f} {unit}"
    return f"{int(nbytes)} B"


def _scale_stats(
    output: Checkpoint, names: Sequence[str], local: bool, count_ones: bool, rng: random.Random
) -> dict[str, Any]:
    """min / median / max of a family of scale tensors, and how many of them were read."""
    first = output.meta(names[0])
    dtype, shape = first.dtype, first.shape
    is_scalar = checkpoint.numel(shape) == 1
    if local and is_scalar:
        chosen = list(names)
    else:
        sampled = _SCALAR_SCALES_SAMPLED if is_scalar else _BLOCK_SCALES_SAMPLED
        chosen = sorted(rng.sample(list(names), min(len(names), sampled)))
    is_exponent = dtype == _EXPONENT_DTYPE
    arrays = []
    for name in chosen:
        count = min(checkpoint.numel(output.meta(name).shape), _VALUES_READ_PER_TENSOR)
        stored = output.read(name, 0, count)
        arrays.append(
            stored.astype(np.int32) - _E8M0_BIAS if is_exponent else checkpoint.f32(stored, dtype)
        )
    values = np.concatenate([np.atleast_1d(array) for array in arrays])

    def show(value: Any) -> str:
        return f"2^{int(value)}" if is_exponent else f"{float(value):.6g}"

    return {
        "dtype": dtype,
        "shape": shape,
        "read": len(chosen),
        "of": len(names),
        "whole": is_scalar,
        "min": show(values.min()),
        "median": show(np.median(values)),
        "max": show(values.max()),
        "ones": int(np.sum(values == 1.0)) if count_ones else None,
        "values": int(values.size),
    }


def _side(headers: Sequence[TensorHeader], with_params: bool) -> dict[str, Any]:
    """One side (before or after) of a tensor kind."""
    side: dict[str, Any] = {
        "count": len(headers),
        "dtypes": sorted({header.dtype for header in headers}),
        "shapes": sorted({tuple(header.shape) for header in headers}),
        "bytes": sum(header.nbytes for header in headers),
    }
    if with_params:
        side["params"] = sum(checkpoint.numel(header.shape) for header in headers)
    return side


def _layouts(headers: Sequence[TensorHeader]) -> set[tuple[str, tuple[int, ...]]]:
    return {(header.dtype, tuple(header.shape)) for header in headers}


def _group_rows(model: Model, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The totals of each report group, in the order the model config lists its roles."""
    groups = []
    for role in dict.fromkeys([*(role for role, _ in model.roles), UNMATCHED_ROLE]):
        members = [row for row in rows if row["role"] == role]
        if not members:
            continue
        params = sum(row["before"]["params"] for row in members)
        bytes_after = sum(row["after"]["bytes"] for row in members)
        schemes = sorted({row["scheme"] for row in members if row["scheme"]})
        weights = [row for row in members if not row["is_scale"]]
        if schemes:
            treatment = " + ".join(SCHEMES[scheme].label for scheme in schemes)
        elif all(row["what"].startswith("unchanged") for row in members):
            treatment = "unchanged"
        else:
            treatment = "see below"
        groups.append(
            {
                "role": role,
                "tensors_before": sum(row["before"]["count"] for row in members),
                "tensors_after": sum(row["after"]["count"] for row in members),
                "params": params,
                "dtypes_before": sorted({d for row in weights for d in row["before"]["dtypes"]}),
                "dtypes_after": sorted({d for row in weights for d in row["after"]["dtypes"]}),
                "bytes_before": sum(row["before"]["bytes"] for row in members),
                "bytes_after": bytes_after,
                "bits_per_param": 8 * bytes_after / params if params else 0.0,
                "treatment": treatment,
            }
        )
    return groups


def _quantized_names(
    model: Model, recipe: Recipe, members: Mapping[str, Sequence[str]]
) -> tuple[dict[str, str], dict[str, tuple[str, bool]]]:
    """(weight tensor -> its scheme, scale tensor -> (its meaning, is it an activation scale))."""
    scheme_of: dict[str, str] = {}
    added: dict[str, tuple[str, bool]] = {}
    for scheme, names in members.items():
        for name in names:
            scheme_of[model.weight_name(name)] = scheme
            for scale in SCHEMES[scheme].scale_tensors:
                meaning = scale.meaning
                if scale.is_activation_scale and not recipe.calibrated:
                    meaning += _NOT_CALIBRATED_NOTE
                added[name + scale.suffix] = (meaning, scale.is_activation_scale)
    return scheme_of, added


def _group_by_kind(
    model: Model, before: Mapping[str, TensorHeader], after: Mapping[str, TensorHeader]
) -> dict[tuple[str, str], dict[str, list[Any]]]:
    """Tensors of the same kind (same name once indices are replaced) share an entry."""
    kinds: dict[tuple[str, str], dict[str, list[Any]]] = {}
    for name in sorted(set(before) | set(after)):
        entry = kinds.setdefault(
            (model.role(name), kind(name)), {"before": [], "after": [], "names": []}
        )
        entry["names"].append(name)
        if name in before:
            entry["before"].append(before[name])
        if name in after:
            entry["after"].append(after[name])
    return kinds


def _what_was_kept(first: str, entry: Mapping[str, list[Any]], carried: Sequence[str]) -> str:
    """What happened to a kind of tensor that both checkpoints have and no recipe group covers."""
    if any(first.startswith(prefix) for prefix in carried):
        return _CARRIED
    if _layouts(entry["before"]) == _layouts(entry["after"]):
        return "unchanged"
    return "CHANGED: dtype or shape differs, but no recipe group covers it"


def _what_happened(
    first: str,
    entry: Mapping[str, list[Any]],
    scheme_of: Mapping[str, str],
    added: Mapping[str, tuple[str, bool]],
    carried: Sequence[str],
) -> str:
    """What happened to a kind of tensor, judged by its first tensor and by both sides' layouts."""
    if first in scheme_of:
        return f"quantized to {SCHEMES[scheme_of[first]].label}"
    if first in added:
        return "added: " + added[first][0]
    if not entry["after"]:
        return "DROPPED: in the source, not in the output"
    if not entry["before"]:
        return "added"
    return _what_was_kept(first, entry, carried)


def _totals(
    before: Mapping[str, TensorHeader],
    after: Mapping[str, TensorHeader],
    members: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    return {
        "tensors_before": len(before),
        "tensors_after": len(after),
        "params": sum(checkpoint.numel(header.shape) for header in before.values()),
        "bytes_before": sum(header.nbytes for header in before.values()),
        "bytes_after": sum(header.nbytes for header in after.values()),
        "quantized": {scheme: len(names) for scheme, names in members.items()},
        "bias_tensors": sum("bias" in name for name in before),
        "bias_changed": sum("bias" in name and after.get(name) != before[name] for name in before),
    }


def build(
    source: Checkpoint,
    output: Checkpoint,
    model: Model,
    recipe: Recipe,
    checkpoint_config: Mapping[str, Any],
    *,
    verification: Mapping[str, Any] | None = None,
    checks: Mapping[str, Any] | None = None,
    info: Mapping[str, Any] | None = None,
    source_uri: str | None = None,
    output_uri: str | None = None,
) -> Report:
    """Everything the report shows, as data.

    verification: the result of ptqkit.verification.verify, if it was run.
    checks:       the engine's structure checks ({"fails": [...]} and facts), if any.
    info:         rows for the report's header table (tool, date, device, ...).
    source_uri, output_uri: what the report names as source and output, when the checkpoints were read
                  from local copies.
    """
    rng = random.Random(_SAMPLING_SEED)  # noqa: S311  sampling, not security
    before, after = source.all_meta(), output.all_meta()
    members = {
        scheme: model.members(recipe, scheme, checkpoint_config) for scheme in recipe.schemes
    }
    scheme_of, added = _quantized_names(model, recipe, members)
    carried = model.carry_prefixes(checkpoint_config)

    rows: list[dict[str, Any]] = []
    for (role, pattern), entry in _group_by_kind(model, before, after).items():
        first = entry["names"][0]
        rows.append(
            {
                "role": role,
                "tensor": pattern,
                "what": _what_happened(first, entry, scheme_of, added, carried),
                "before": _side(entry["before"], with_params=True),
                "after": _side(entry["after"], with_params=False),
                "scheme": scheme_of.get(first),
                "is_scale": first in added,
                "names": entry["names"],
            }
        )

    local = not is_remote(output.uri)
    scales = []
    for row in rows:
        present = [name for name in row["names"] if name in after]
        if row["is_scale"] and present:
            meaning, is_activation_scale = added[row["names"][0]]
            stats = _scale_stats(output, present, local, is_activation_scale, rng)
            scales.append({"role": row["role"], "tensor": row["tensor"], "note": meaning, **stats})

    return {
        "model": model.title,
        "recipe": recipe.name,
        "recipe_title": recipe.title,
        "info": dict(info or {}),
        "source": source_uri or source.uri,
        "output": output_uri or output.uri,
        "totals": _totals(before, after, members),
        "by_role": _group_rows(model, rows),
        "kinds": [{key: value for key, value in row.items() if key != "names"} for row in rows],
        "scales": scales,
        "verify": verification,
        "checks": checks,
    }


def failures(report: Mapping[str, Any]) -> list[str]:
    """Everything a report says is wrong: failed verification and failed structure checks."""
    verification, checks = report.get("verify") or {}, report.get("checks") or {}
    return [*verification.get("fails", []), *checks.get("fails", [])]
