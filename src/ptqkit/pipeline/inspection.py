"""The before/after report of an output that exists: what `ptq report` does."""

from __future__ import annotations

from ptqkit import config, engines, report, verification
from ptqkit.checkpoint import Checkpoint
from ptqkit.checkpoint.layout import (
    CONFIG,
    PROVENANCE,
)
from ptqkit.errors import (
    UsageError,
)
from ptqkit.pipeline import preflight
from ptqkit.pipeline.options import HEADER_FIELDS, Inspection
from ptqkit.storage import Store

_INSPECT_HEADER_FIELDS = (*HEADER_FIELDS, "modelopt")


def inspect_output(
    src: str,
    ckpt: str,
    recipe_name: str,
    *,
    model_name: str | None = None,
    src_profile: str | None = None,
    ckpt_profile: str | None = None,
    samples: int = verification.DEFAULT_SAMPLES,
    full: bool = False,
    with_verify: bool = True,
) -> Inspection:
    """The before/after report of the output `ckpt` against `src`, the BF16 checkpoint it was made from.

    Paths are local, s3:// or hf://. Remote checkpoints are read by byte range.
    """
    source, output = Checkpoint(Store(src_profile), src), Checkpoint(Store(ckpt_profile), ckpt)
    checkpoint_config = source.json(CONFIG)
    model = config.find(checkpoint_config, model_name)
    if config.source_format(checkpoint_config) != config.BF16:
        raise UsageError(
            "--src must be the BF16 checkpoint the output was quantized from (for an FP8 export, "
            "its dequantized bf16/ folder)"
        )
    (recipe,) = preflight.select_recipes(model, [recipe_name])
    verified = None
    if with_verify:
        verified = verification.verify(
            source, output, model, recipe, checkpoint_config, samples=samples, full=full
        )
    provenance = output.json(PROVENANCE) if PROVENANCE in output.files else {}
    checks = engines.get(model.engine).check_output(
        source, output, model, recipe, checkpoint_config
    )
    if checks is None:  # not re-run from the checkpoints: show what the run recorded
        checks = provenance.get("checks")
    info = {key: provenance[key] for key in _INSPECT_HEADER_FIELDS if provenance.get(key)}
    data = report.build(
        source,
        output,
        model,
        recipe,
        checkpoint_config,
        verification=verified,
        checks=checks,
        info=info,
    )
    return Inspection(data, report.markdown(data))
