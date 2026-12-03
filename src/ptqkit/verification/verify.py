"""Bit-wise check of a quantized checkpoint against the checkpoint it was made from.

It reads weights and trusts no config.

  - Unchanged tensors must be bit-identical to the source.
  - Quantized tensors are re-derived from the source (see `rederive`) and compared with what the checkpoint
    stores. How close "the same" must be is a property of the scheme: see ptqkit.config.schemes.
  - The relative error of the dequantized weights is reported as a sanity bound. It is a property of the
    format: about 0.09 for the 4-bit formats, 0.03 for FP8.

Works on local directories and remote prefixes alike; remote checkpoints are read by byte range, so a
multi-terabyte model is verified from a laptop by sampling.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ptqkit.checkpoint import Checkpoint
from ptqkit.config.schemes import SCHEMES
from ptqkit.storage import is_remote
from ptqkit.verification.rederive import DEFAULT_ROWS, Measurement, measure

if TYPE_CHECKING:
    from ptqkit.config import Model, Recipe

log = logging.getLogger(__name__)

DEFAULT_SAMPLES = 32  # quantized modules compared per scheme

_LOCAL_CHUNK = 8 * 2**20  # head and tail compared of a large unchanged tensor
_REMOTE_CHUNK = 2**20
_FULL_COMPARE_SPAN = 64 * 2**20
_LOCAL_UNCHANGED_SAMPLES = 64
_REMOTE_UNCHANGED_SAMPLES = 24
_EXAMPLES = 10  # names listed per kind of failure
_PROGRESS_EVERY = 500


def _same_bytes(
    source: Checkpoint, output: Checkpoint, name: str, full: bool, chunk: int
) -> tuple[bool, int]:
    """(are the compared bytes equal, how many were compared). Large tensors: head and tail unless `full`."""
    nbytes = source.meta(name).nbytes
    if full or nbytes <= 2 * chunk:
        spans = [
            (offset, min(_FULL_COMPARE_SPAN, nbytes - offset))
            for offset in range(0, nbytes, _FULL_COMPARE_SPAN)
        ] or [(0, 0)]
    else:
        spans = [(0, chunk), (nbytes - chunk, chunk)]
    compared = 0
    for offset, length in spans:
        if source.raw(name, offset, length) != output.raw(name, offset, length):
            return False, compared
        compared += length
    return True, compared


def _verify_unchanged(
    source: Checkpoint,
    output: Checkpoint,
    quantized: set[str],
    *,
    samples: int,
    full: bool,
    chunk: int,
    rng: random.Random,
) -> tuple[dict[str, Any], list[str]]:
    """Unchanged tensors: same dtype, shape and size everywhere; same bytes where compared."""
    before, after = source.all_meta(), output.all_meta()
    kept = sorted(set(before) - quantized)
    reshaped = [name for name in kept if after.get(name) != before[name]]
    reshaped_set = set(reshaped)
    comparable = [name for name in kept if name not in reshaped_set]
    if not full and len(comparable) > samples:
        comparable = sorted(rng.sample(comparable, samples))
    different, bytes_compared = [], 0
    for done, name in enumerate(comparable, start=1):
        same, nbytes = _same_bytes(source, output, name, full, chunk)
        bytes_compared += nbytes
        if not same:
            different.append(name)
        if full and done % _PROGRESS_EVERY == 0:
            log.info("  compared %d/%d unchanged tensors", done, len(comparable))
    result = {
        "tensors": len(kept),
        "compared": len(comparable),
        "bytes_compared": bytes_compared,
        "in_full": bool(full),
        "missing_or_reshaped_count": len(reshaped),
        "different_count": len(different),
        "missing_or_reshaped": reshaped[:_EXAMPLES],
        "different": different[:_EXAMPLES],
    }
    fails = []
    if reshaped:
        fails.append(
            f"{len(reshaped)} unchanged tensors are missing or differ in dtype/shape, "
            f"e.g. {reshaped[0]}"
        )
    if different:
        fails.append(
            f"{len(different)} of {len(comparable)} unchanged tensors are not bit-identical, "
            f"e.g. {different[0]}"
        )
    return result, fails


def _summarize(
    scheme: str, total: int, names: Sequence[str], measurements: Sequence[Measurement]
) -> tuple[dict[str, Any], list[str]]:
    """The measurements of one scheme as minima, medians and maxima, and what fails its thresholds."""
    limits = SCHEMES[scheme]
    summary: dict[str, Any] = {"modules": total, "compared": len(names)}
    fails = []
    for key in measurements[0]:
        values = [measurement[key] for measurement in measurements]
        if key.endswith("_match"):
            summary[key + "_min"] = min(values)
            below = [
                name
                for name, measurement in zip(names, measurements, strict=True)
                if measurement[key] < limits.min_match
            ]
            if below:
                fails.append(
                    f"{scheme}: {key.replace('_', ' ')} below {limits.min_match:.4%} in "
                    f"{len(below)} of {len(names)} compared, e.g. {below[0]} ({min(values):.4%}): "
                    f"not quantized from this source"
                )
        elif key == "rel_error":
            summary["rel_error_median"] = float(np.median(values))
            summary["rel_error_max"] = max(values)
            if max(values) > limits.max_relative_error:
                fails.append(
                    f"{scheme}: dequantized weights are {max(values):.3f} away from the source "
                    f"(relative), above the format's bound {limits.max_relative_error}"
                )
        elif key == "ties":
            summary["ties_max"] = max(values)
    return summary, fails


def verify(
    source: Checkpoint,
    output: Checkpoint,
    model: Model,
    recipe: Recipe,
    checkpoint_config: Mapping[str, Any],
    *,
    samples: int = DEFAULT_SAMPLES,
    rows: int = DEFAULT_ROWS,
    unchanged_samples: int | None = None,
    full: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare `output` (what `recipe` produced) with `source` (the BF16 it was quantized from).

    samples:            quantized modules compared per scheme; 0 compares all of them.
    rows:               output rows of each compared module.
    unchanged_samples:  unchanged tensors compared; default 64 (24 when a side is remote).
    full:               compare every byte of every unchanged tensor instead of a sample.

    Returns a report whose "fails" list is empty when everything matches.
    """
    rng = random.Random(seed)  # noqa: S311  sampling, not security
    remote = is_remote(source.uri) or is_remote(output.uri)
    chunk = _REMOTE_CHUNK if remote else _LOCAL_CHUNK
    if not unchanged_samples:
        unchanged_samples = _REMOTE_UNCHANGED_SAMPLES if remote else _LOCAL_UNCHANGED_SAMPLES
    members = {
        scheme: sorted(model.members(recipe, scheme, checkpoint_config))
        for scheme in recipe.schemes
    }
    quantized = {model.weight_name(name) for names in members.values() for name in names}

    report: dict[str, Any] = {"samples_per_scheme": samples, "rows": rows}
    report["unchanged"], fails = _verify_unchanged(
        source, output, quantized, samples=unchanged_samples, full=full, chunk=chunk, rng=rng
    )
    for scheme, names in members.items():
        if not names:
            continue
        chosen = names
        if samples and len(names) > samples:
            chosen = sorted(rng.sample(names, samples))
        try:
            measurements = [
                measure(scheme, source, output, name, rows=rows, rng=rng) for name in chosen
            ]
        except (KeyError, ValueError) as error:  # a tensor the scheme needs is missing or too short
            fails.append(
                f"{scheme}: the output does not hold what this recipe writes ({error}): "
                f"is it the output of another recipe?"
            )
            continue
        report[scheme], scheme_fails = _summarize(scheme, len(names), chosen, measurements)
        fails += scheme_fails
    report["fails"] = fails
    return report
