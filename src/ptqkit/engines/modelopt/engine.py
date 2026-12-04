"""The ModelOpt engine as the pipeline sees it."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import sys
from typing import TYPE_CHECKING, Any

from ptqkit.checkpoint.layout import PROVENANCE
from ptqkit.engines.base import Engine, RunContext
from ptqkit.engines.modelopt import block_fp8, hf_ptq, postprocess
from ptqkit.engines.modelopt.process import run_logged
from ptqkit.errors import EngineError, UsageError
from ptqkit.hardware import GIB, Hardware, Plan, PlanRequest, with_disk_check

if TYPE_CHECKING:
    from ptqkit.config import Calibration, Derivation, Model, Recipe

log = logging.getLogger(__name__)

NVFP4 = "nvfp4"
FP8 = "fp8"
FP8_BLOCK = "fp8_block"
BF16 = "bf16"
BF16_FOLDER = "bf16"  # in the work directory: the BF16 form of a block-FP8 source
DEQUANT_REPORT = "_dequant_report.json"  # written last by dequant_fp8: the BF16 form is complete
DERIVE_REPORT = "_derive_report.json"
_OFFLOAD_FOLDER = "offload"

# Where the plan's numbers come from:
#   CPU: GLM-5.3 (1.37 TiB BF16) peaked at 1.36 TiB of resident memory in calibration, batch 32, on 96 CPUs
#        (both calibrated recipes). So RAM needed = 1.10 x the BF16 size. Measured.
#   GPU: the model must fit in 70% of the GPU memory (hf_ptq's --gpu_max_mem_percentage), or the rest is
#        offloaded to RAM. Not measured at this size: an estimate from hf_ptq's own rule.
#   Output: NVFP4 experts-only is 0.31 x BF16 (GLM-5.3: 432 GiB of 1403).
CPU_RAM_PER_BF16_BYTE = 1.10
CPU_CALIBRATION_BATCH = 32
GPU_MEMORY_SHARE = 0.7
GPU_FIT_MARGIN = 1.05
RAM_SHARE_FOR_OFFLOAD = 0.8
OUTPUT_SIZE_RATIO = 0.31
MAX_WORKERS = 24
_AUTO_BATCH = 0  # hf_ptq sizes the batch itself on GPU
_LONG_LIST = 8  # a list this long is summarized in provenance.json


def _summarize(value: Any) -> Any:
    if isinstance(value, list) and len(value) >= _LONG_LIST:
        return f"{len(value)} items"
    return value


def _read_json(path: str) -> Any:
    with open(path) as file:
        return json.load(file)


class ModelOptEngine(Engine):
    """NVFP4 and FP8 through NVIDIA ModelOpt's hf_ptq, calibrated or not."""

    name = "modelopt"
    schemes = (NVFP4, FP8, FP8_BLOCK)
    weight_suffix = ".weight"  # groups name modules

    def validate_recipe(self, recipe: Recipe) -> None:
        block_groups = recipe.groups(FP8_BLOCK)
        if recipe.derive:
            if bool(recipe.derive.scales) == bool(block_groups):
                raise ValueError(
                    "`derive` needs either `scales`, a recipe to take activation scales from, or "
                    "fp8_block groups to convert in the base's output: one of the two"
                )
            return
        if block_groups:
            raise ValueError(
                "has fp8_block groups, which are made from a finished output: add "
                "`derive: { base: <recipe> }`"
            )
        if not (recipe.file and os.path.isfile(recipe.file)):
            raise ValueError(
                "needs `file`, a ModelOpt recipe next to the config file or among the recipes "
                f"shipped with ptqkit (looked for {recipe.file})"
            )
        if recipe.calibration is None:
            raise ValueError("needs `calib`: its datasets and sample counts")

    # ---- plan -----------------------------------------------------------------------------------

    def plan(self, hardware: Hardware, request: PlanRequest) -> Plan:
        notes, errors = list(hardware.notes), []
        bf16 = request.bf16_bytes
        gpu_usable = GPU_MEMORY_SHARE * hardware.gpu_memory
        ram_for_offload = RAM_SHARE_FOR_OFFLOAD * hardware.ram
        need_on_cpu = int(CPU_RAM_PER_BF16_BYTE * bf16)
        fits_gpu = bool(hardware.gpus) and gpu_usable >= GPU_FIT_MARGIN * bf16
        fits_cpu = hardware.ram >= need_on_cpu
        fits_offload = (
            bool(hardware.gpus) and gpu_usable + ram_for_offload >= CPU_RAM_PER_BF16_BYTE * bf16
        )
        if request.device != "auto":
            device = request.device
        elif fits_gpu:
            device = "cuda"
        elif fits_cpu:
            device = "cpu"
        else:
            device = "cuda" if fits_offload else "cpu"

        offload_gib = 0
        if device == "cuda":
            if not hardware.gpus:
                errors.append("--device cuda, but no GPU is visible")
            elif not fits_gpu:
                offload_gib = math.ceil((CPU_RAM_PER_BF16_BYTE * bf16 - gpu_usable) / GIB)
                if not fits_offload:
                    errors.append(
                        f"the model ({bf16 / GIB:.0f} GiB in BF16) does not fit in 70% of the GPU "
                        f"memory ({gpu_usable / GIB:.0f} GiB) plus 80% of the RAM "
                        f"({ram_for_offload / GIB:.0f} GiB)"
                    )
                else:
                    notes.append(
                        "the model does not fit on the GPUs alone; part of it is offloaded to RAM "
                        "(slower)"
                    )
            need_ram = offload_gib * GIB
            batch_size = _AUTO_BATCH
        else:
            need_ram = need_on_cpu
            if not fits_cpu:
                errors.append(
                    f"calibration on CPU needs about {need_on_cpu / GIB:.0f} GiB of RAM (1.10 x the "
                    f"{bf16 / GIB:.0f} GiB BF16 model); this machine has {hardware.ram / GIB:.0f} GiB"
                )
            batch_size = CPU_CALIBRATION_BATCH
            if hardware.gpus and request.device == "auto":
                notes.append(
                    f"GPUs are present but too small for this model without offloading "
                    f"({gpu_usable / GIB:.0f} GiB usable of {GPU_FIT_MARGIN * bf16 / GIB:.0f} "
                    f"needed); using CPU"
                )

        need_disk = int(OUTPUT_SIZE_RATIO * bf16 * request.outputs)
        if request.source_format == FP8:
            need_disk += bf16  # the BF16 form of the source
        if request.source_is_remote:
            need_disk += request.source_bytes
        plan = Plan(
            device=device,
            batch_size=batch_size,
            workers=max(1, min(MAX_WORKERS, hardware.cpus)),
            offload_gib=offload_gib,
            need_ram=need_ram,
            need_disk=need_disk,
            notes=tuple(notes),
            errors=tuple(errors),
        )
        return with_disk_check(hardware, plan)

    # ---- prepare --------------------------------------------------------------------------------

    def prepare(self, ctx: RunContext) -> str:
        """The BF16 directory ModelOpt reads: the source itself, or <work>/bf16 made from a block-FP8 one."""
        if ctx.source_format == BF16:
            return ctx.source_dir
        bf16_dir = os.path.join(ctx.work_dir, BF16_FOLDER)
        if os.path.isfile(os.path.join(bf16_dir, DEQUANT_REPORT)):
            log.info("bf16 done already: %s", bf16_dir)
            return bf16_dir
        log.info("dequantize -> %s", bf16_dir)
        command = [
            sys.executable,
            "-m",
            "ptqkit.engines.modelopt.dequant_fp8",
            ctx.source_dir,
            bf16_dir,
            "--workers",
            str(ctx.plan.workers),
        ]
        if ctx.reference_index:
            command += ["--ref-index", ctx.reference_index]
        run_logged(command)
        return bf16_dir

    # ---- quantize -------------------------------------------------------------------------------

    def quantize(self, ctx: RunContext, recipe: Recipe, out_dir: str) -> dict[str, Any]:
        if recipe.derive:
            return self._derive(ctx, recipe, recipe.derive, out_dir)
        if recipe.calibration is None or not recipe.file:
            raise EngineError(
                f"{recipe.name} is not a ModelOpt recipe: it has no `file` or no `calib`"
            )
        return self._run_hf_ptq(ctx, recipe, recipe.file, recipe.calibration, out_dir)

    def _run_hf_ptq(
        self,
        ctx: RunContext,
        recipe: Recipe,
        recipe_file: str,
        calibration: Calibration,
        out_dir: str,
    ) -> dict[str, Any]:
        """One calibrated or uncalibrated recipe: hf_ptq, then postprocess."""
        shutil.rmtree(out_dir, ignore_errors=True)  # leftovers of an interrupted run
        offload_dir = os.path.join(ctx.work_dir, _OFFLOAD_FOLDER)
        shutil.rmtree(offload_dir, ignore_errors=True)

        resolved = hf_ptq.resolve_calibration(calibration, ctx.calib_dir)
        counts = list(calibration.samples)
        batch_size = calibration.batch_size
        if batch_size is None:
            batch_size = ctx.plan.batch_size
        # An uncalibrated recipe reads one sample and uses none: there is nothing to override.
        if recipe.calibrated:
            if ctx.calib_samples:
                counts = [ctx.calib_samples] * len(counts)
            if ctx.batch_size is not None:
                batch_size = ctx.batch_size
        calib_size = ",".join(map(str, counts))
        calib_seq = ctx.calib_seq or calibration.seq_len

        arguments = [
            "--pyt_ckpt_path", ctx.bf16_dir,
            "--recipe", recipe_file,
            "--export_path", out_dir,
            "--dataset", ",".join(resolved.datasets),
            "--calib_size", calib_size,
            "--calib_seq", str(calib_seq),
            "--batch_size", str(batch_size),
            "--skip_generate",
        ]  # fmt: skip
        env = dict(os.environ)
        if ctx.plan.device == "cpu":
            arguments += ["--device", "cpu"]
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            arguments += [
                "--gpu_max_mem_percentage", str(GPU_MEMORY_SHARE),
                "--offload_folder", offload_dir,
                "--max_cpu_memory_gb", str(max(ctx.plan.offload_gib, 1)),
            ]  # fmt: skip
        if resolved.offline:
            env["HF_HUB_OFFLINE"] = "1"
        log.info("%s: hf_ptq %s", recipe.name, " ".join(arguments))
        run_logged(
            [sys.executable, hf_ptq.script(ctx.plan.device), *arguments],
            os.path.join(ctx.work_dir, f"{recipe.name}-hf_ptq.log"),
            env,
        )
        shutil.rmtree(offload_dir, ignore_errors=True)

        log.info("%s: postprocess", recipe.name)
        report = postprocess.run(ctx.bf16_dir, out_dir, ctx.model, recipe, ctx.checkpoint_config)
        with open(os.path.join(ctx.work_dir, f"{recipe.name}-postprocess.json"), "w") as file:
            json.dump(report, file, indent=1)
        return {
            "recipe_file": os.path.basename(recipe_file),
            "calib": resolved.record,
            "calib_size": calib_size,
            "calib_seq": calib_seq,
            "batch_size": batch_size,
            **hf_ptq.versions(),
            "checks": report["checks"],
            "postprocess": {
                key: _summarize(value) for key, value in report.items() if key != "checks"
            },
        }

    def _derive(
        self, ctx: RunContext, recipe: Recipe, derivation: Derivation, out_dir: str
    ) -> dict[str, Any]:
        """A recipe built from finished outputs: `base`, with the expert input_scale tensors of `scales` or
        with the recipe's fp8_block groups converted."""
        folders = {
            name: os.path.join(ctx.work_dir, ctx.model.recipes[name].out)
            for name in derivation.recipes
        }
        for folder in folders.values():
            if not os.path.isfile(os.path.join(folder, PROVENANCE)):
                raise UsageError(
                    f"{recipe.name} needs a finished {folder}: run its recipe first, "
                    "or in the same command"
                )
        base = folders[derivation.base]
        shutil.rmtree(out_dir, ignore_errors=True)
        if derivation.scales:
            produced = self._take_scales(
                recipe, ctx.model, base, folders[derivation.scales], out_dir
            )
        else:
            produced = self._to_block_fp8(ctx, recipe, base, out_dir)
        report = postprocess.run(
            ctx.bf16_dir, out_dir, ctx.model, recipe, ctx.checkpoint_config, check_only=True
        )
        return {
            "derived_from": {
                name: _read_json(os.path.join(folder, PROVENANCE))
                for name, folder in folders.items()
            },
            **produced,
            "checks": report["checks"],
        }

    @staticmethod
    def _take_scales(
        recipe: Recipe, model: Model, base: str, scales: str, out_dir: str
    ) -> dict[str, Any]:
        """`base` with the expert input_scale tensors of `scales`, in a child process (it needs torch)."""
        # Matches the tensors of the quantized expert modules: "<module>." and whatever follows.
        expert_tensors = "|".join(
            model.pattern(group).pattern.rstrip("$") + r"\." for group in recipe.groups(NVFP4)
        )
        log.info("%s: derive from %s and %s", recipe.name, base, scales)
        command = [
            sys.executable, "-m", "ptqkit.engines.modelopt.derive_scales",
            "--base", base,
            "--scales", scales,
            "--out", out_dir,
            "--expert-regex", expert_tensors,
        ]  # fmt: skip
        run_logged(command)
        return {"derive": _read_json(os.path.join(out_dir, DERIVE_REPORT))}

    @staticmethod
    def _to_block_fp8(ctx: RunContext, recipe: Recipe, base: str, out_dir: str) -> dict[str, Any]:
        """`base` with the modules of the recipe's fp8_block groups in block FP8."""
        modules = ctx.model.members(recipe, FP8_BLOCK, ctx.checkpoint_config)
        log.info("%s: %d modules of %s to block FP8", recipe.name, len(modules), base)
        try:
            return {"block_fp8": block_fp8.convert(base, out_dir, modules)}
        except ValueError as error:
            raise EngineError(f"{recipe.name}: {error}") from None
