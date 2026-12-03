"""The weight-only engine as the pipeline sees it."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ptqkit.checkpoint import Checkpoint
from ptqkit.engines.base import Engine, RunContext
from ptqkit.engines.weight_only import convert
from ptqkit.engines.weight_only.formats import FORMATS, WeightFormat
from ptqkit.hardware import GIB, Hardware, Plan, PlanRequest, with_disk_check
from ptqkit.storage import Store

if TYPE_CHECKING:
    from ptqkit.config import Model, Recipe

log = logging.getLogger(__name__)

# A worker converts one shard at a time. Measured at Ergo's expert size: it holds about 2 GiB for MXFP4, and
# less for NVFP4 (1.2 GiB with 8 experts in a tensor; 256 add 0.5 GiB of block scales).
WORKER_RAM = 2 * GIB
RAM_SHARE_FOR_WORKERS = 0.8


def _format_of(recipe: Recipe) -> WeightFormat:
    """The one format a recipe writes."""
    (scheme,) = recipe.schemes
    return FORMATS[scheme]


class WeightOnlyEngine(Engine):
    """Fused expert tensors to MXFP4 or NVFP4, from the weights alone. No calibration; CPU only."""

    name = "weight_only"
    schemes = tuple(FORMATS)
    weight_suffix = ""  # groups name the fused expert tensors themselves

    def validate_recipe(self, recipe: Recipe) -> None:
        if recipe.derive:
            raise ValueError("uses `derive`, which the weight_only engine does not have")
        if len(recipe.schemes) != 1:
            raise ValueError(
                f"uses {' and '.join(recipe.schemes)}; the weight_only engine writes one format "
                f"per output"
            )

    def plan(self, hardware: Hardware, request: PlanRequest) -> Plan:
        notes = list(hardware.notes)
        workers = max(
            1, min(hardware.cpus, int(hardware.ram * RAM_SHARE_FOR_WORKERS) // WORKER_RAM)
        )
        # The formats of the outputs; every format, if the request does not say.
        formats = [FORMATS[scheme] for scheme in request.schemes] or list(FORMATS.values())
        output_ratio = max(weight_format.output_ratio for weight_format in formats)
        need_disk = int(output_ratio * request.bf16_bytes * request.outputs)
        if request.source_is_remote:
            need_disk += request.source_bytes
        if request.device == "cuda":
            notes.append(
                "the conversion is weight-only arithmetic and runs on CPU; --device cuda is ignored"
            )
        plan = Plan(
            device="cpu",
            batch_size=None,
            workers=workers,
            offload_gib=0,
            need_ram=workers * WORKER_RAM,
            need_disk=need_disk,
            notes=tuple(notes),
        )
        return with_disk_check(hardware, plan)

    def quantize(self, ctx: RunContext, recipe: Recipe, out_dir: str) -> dict[str, Any]:
        weight_format = _format_of(recipe)
        experts = ctx.model.members(recipe, weight_format.scheme, ctx.checkpoint_config)
        log.info(
            "%s: %s, %d expert tensors -> %s",
            recipe.name,
            weight_format.label,
            len(experts),
            out_dir,
        )
        produced = convert.convert(
            ctx.source_dir, out_dir, experts, weight_format, ctx.plan.workers
        )
        local = Store()
        fails = convert.check_structure(
            Checkpoint(local, out_dir), Checkpoint(local, ctx.source_dir), experts, weight_format
        )
        produced["checks"] = {"fails": fails}
        return produced

    def check_output(
        self,
        source: Checkpoint,
        output: Checkpoint,
        model: Model,
        recipe: Recipe,
        checkpoint_config: dict[str, Any],
    ) -> dict[str, Any]:
        # The report checks every group of the model the way the conversion does: by the recipe's groups.
        weight_format = _format_of(recipe)
        experts = model.members(recipe, weight_format.scheme, checkpoint_config)
        return {"fails": convert.check_structure(output, source, experts, weight_format)}
