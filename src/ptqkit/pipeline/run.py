"""A PTQ run from start to finish, for every engine: plan, fetch, quantize, check, verify, report, publish.

Sources, outputs and calibration data are local paths or s3:// URIs. The work happens in a local work
directory; each recipe's output is uploaded when it has passed its checks and its bit-wise verification, with
provenance.json last, so a folder that has provenance.json is complete and one without it is not.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ptqkit import __version__, config, engines, report, verification
from ptqkit.checkpoint import Checkpoint
from ptqkit.checkpoint.layout import (
    PROVENANCE,
    REPORT_HTML,
    REPORT_JSON,
    REPORT_MARKDOWN,
    SOURCE_MARKERS,
    STAGED_MARKER,
)
from ptqkit.config import Recipe
from ptqkit.engines import Engine, RunContext
from ptqkit.errors import (
    ModelConfigError,
    OutputConflictError,
    PlanError,
    UsageError,
    VerificationError,
)
from ptqkit.pipeline import preflight
from ptqkit.pipeline.options import HEADER_FIELDS, RecipeOutcome, RunOptions, RunResult
from ptqkit.pipeline.preflight import Preflight, Source
from ptqkit.storage import Store, is_hf, is_remote, join

log = logging.getLogger(__name__)

# The work directory when --out is remote and --work is not given.
DEFAULT_REMOTE_WORK_DIR = "ptq-work"

_SOURCE_FOLDER = "src"
_CALIB_FOLDER = "calib"
_BF16 = "bf16"

_DEQUANT_TRANSFORM = (
    "block-FP8 (128x128, F32 scale_inv) -> BF16, each value rounded once (round to nearest even)"
)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path: str, data: Any) -> None:
    with open(path, "w") as file:
        json.dump(data, file, indent=1)


@dataclass
class _Session:
    """One run after its preflight passed: what every step needs."""

    options: RunOptions
    source: Source
    engine: Engine
    ctx: RunContext
    out_store: Store
    hardware_summary: str

    def local_dir(self, recipe: Recipe) -> str:
        return os.path.join(self.ctx.work_dir, recipe.out)

    def destination(self, recipe: Recipe) -> str:
        return join(self.options.out, recipe.out)


def _work_dir(options: RunOptions) -> str:
    if options.work:
        return os.path.abspath(options.work)
    return os.path.abspath(DEFAULT_REMOTE_WORK_DIR if is_remote(options.out) else options.out)


def _preflight(options: RunOptions, work_dir: str) -> Preflight:
    """Plan the run and log the plan. Raises if the model config or the machine does not allow it."""
    checked = preflight.check(
        options.src,
        options.recipes,
        work=work_dir,
        device=options.device,
        model_name=options.model,
        src_profile=options.src_profile,
    )
    source, plan = checked.source, checked.plan
    if options.batch_size is not None and plan.batch_size is not None:
        plan = dataclasses.replace(plan, batch_size=options.batch_size)
        checked = dataclasses.replace(checked, plan=plan)
    log.info(
        "%s, source %s (%s, %.1f GiB), recipes %s",
        source.model.title,
        options.src,
        source.format,
        source.size / 2**30,
        " ".join(options.recipes),
    )
    log.info("hardware: %s", checked.hardware.describe())
    for line in plan.describe().splitlines():
        log.info("plan: %s", line)
    if checked.config_errors:
        raise ModelConfigError(
            f"the model config does not describe this checkpoint ({source.model.title}): "
            + "; ".join(checked.config_errors)
        )
    if not plan.fits and not options.force:
        raise PlanError(
            "this run does not fit on this machine (--force runs it anyway): "
            + "; ".join(plan.errors)
        )
    return checked


def _already_done(
    recipes: Sequence[Recipe], options: RunOptions, work_dir: str, out_store: Store
) -> set[str]:
    """The names of the recipes whose output folder is complete.

    Raises OutputConflictError for an output folder that has files but is not complete.
    """
    done = set()
    for recipe in recipes:
        destination = join(options.out, recipe.out)
        if out_store.exists(join(destination, PROVENANCE)):
            log.info("%s: done already at %s", recipe.name, destination)
            done.add(recipe.name)
            continue
        local = os.path.join(work_dir, recipe.out)
        written_in_place = not is_remote(options.out) and os.path.realpath(
            destination
        ) == os.path.realpath(local)
        if not written_in_place and out_store.list(destination):
            raise OutputConflictError(
                f"{destination} has files but no {PROVENANCE}: an unfinished upload. "
                "Ask before deleting it."
            )
    return done


def _download(uri: str, store: Store, local_dir: str, exclude: Sequence[str] = ()) -> str:
    log.info("download %s -> %s", uri, local_dir)
    store.download(uri, local_dir, exclude=exclude)
    return local_dir


def _open_session(
    options: RunOptions, checked: Preflight, work_dir: str, out_store: Store
) -> _Session:
    """Fetch the inputs and prepare the source for the engine."""
    source, plan = checked.source, checked.plan
    source_dir = os.path.abspath(options.src)
    if is_remote(options.src):
        source_dir = _download(
            options.src,
            Store(options.src_profile),
            os.path.join(work_dir, _SOURCE_FOLDER),
            exclude=SOURCE_MARKERS,
        )
    calib_dir = options.calib
    if options.calib and is_remote(options.calib):
        calib_store = Store(options.calib_profile or options.out_profile)
        calib_dir = _download(options.calib, calib_store, os.path.join(work_dir, _CALIB_FOLDER))
    engine = engines.get(source.model.engine)
    ctx = RunContext(
        model=source.model,
        checkpoint_config=source.checkpoint_config,
        source_format=source.format,
        source_dir=source_dir,
        work_dir=work_dir,
        plan=plan,
        calib_dir=calib_dir,
        reference_index=options.ref_index,
        calib_samples=options.calib_samples,
        calib_seq=options.calib_seq,
        batch_size=options.batch_size,
    )
    ctx.bf16_dir = engine.prepare(ctx)
    return _Session(
        options=options,
        source=source,
        engine=engine,
        ctx=ctx,
        out_store=out_store,
        hardware_summary=checked.hardware.describe(),
    )


def _stage(store: Store, local_dir: str, destination: str, record: Mapping[str, Any]) -> None:
    """Keep a copy of an input next to the outputs; the marker goes last."""
    if store.exists(join(destination, STAGED_MARKER)):
        log.info("staged already: %s", destination)
        return
    files = store.upload(local_dir, destination)
    marker = {**record, "files": len(files), "bytes": sum(files.values()), "staged_utc": _utc_now()}
    store.write(join(destination, STAGED_MARKER), json.dumps(marker, indent=1).encode())
    log.info("staged %d files -> %s", len(files), destination)


def _stage_inputs(session: _Session) -> None:
    """Keep the source, and its BF16 form if that was made, under the output location."""
    options, ctx = session.options, session.ctx
    staged_source = join(options.out, session.source.format)
    _stage(session.out_store, ctx.source_dir, staged_source, {"source": options.src})
    if ctx.bf16_dir != ctx.source_dir:
        record = {
            "derived_from": staged_source,
            "transform": _DEQUANT_TRANSFORM,
            "script": f"ptqkit {__version__} dequant_fp8",
        }
        _stage(session.out_store, ctx.bf16_dir, join(options.out, _BF16), record)


def _fetch_dependencies(session: _Session, recipe: Recipe) -> None:
    """Bring the finished outputs a derived recipe is built from into the work directory."""
    for name in recipe.depends_on:
        dependency = session.ctx.model.recipes[name]
        local, remote = session.local_dir(dependency), session.destination(dependency)
        if os.path.isfile(os.path.join(local, PROVENANCE)):
            continue
        if session.out_store.exists(join(remote, PROVENANCE)):
            log.info("%s: reuse %s", recipe.name, remote)
            session.out_store.download(remote, local)


def _quantize_and_verify(session: _Session, recipe: Recipe) -> None:
    """Produce one recipe's output in the work directory, verify it, write its report and provenance.

    Raises VerificationError, leaving the report but no provenance.json, if anything fails.
    """
    options, ctx, source = session.options, session.ctx, session.source
    out_dir = session.local_dir(recipe)
    started = time.time()
    _fetch_dependencies(session, recipe)
    produced = session.engine.quantize(ctx, recipe, out_dir)

    log.info("%s: verify against the source, bit-wise", recipe.name)
    local = Store()
    source_ckpt, output_ckpt = Checkpoint(local, ctx.bf16_dir), Checkpoint(local, out_dir)
    verified = verification.verify(
        source_ckpt,
        output_ckpt,
        ctx.model,
        recipe,
        ctx.checkpoint_config,
        samples=options.verify_samples,
        full=options.verify_full,
    )
    provenance = {
        "tool": f"ptqkit {__version__}",
        "model": ctx.model.name,
        "recipe": recipe.name,
        "recipe_title": recipe.title,
        "source": options.src,
        "source_format": source.format,
        "engine": ctx.model.engine,
        "device": ctx.plan.device,
        "hardware": session.hardware_summary,
        "node": os.environ.get("NODE_NAME") or platform.node(),
        **produced,
        "verify": verified,
        "minutes": round((time.time() - started) / 60, 1),
        "finished_utc": _utc_now(),
    }
    info = {key: provenance[key] for key in HEADER_FIELDS if provenance.get(key)}
    if (
        source.format != config.BF16
    ):  # the report's "before" columns describe what the quantizer read
        before = f"the source's BF16 form ({source.format} dequantized, each value rounded once)"
        info = {"before is": before, **info}
    data = report.build(
        source_ckpt,
        output_ckpt,
        ctx.model,
        recipe,
        ctx.checkpoint_config,
        verification=verified,
        checks=produced.get("checks"),
        info=info,
        source_uri=options.src,
        output_uri=session.destination(recipe),
    )
    report_path = os.path.join(out_dir, REPORT_MARKDOWN)
    with open(report_path, "w") as file:
        file.write(report.markdown(data))
    with open(os.path.join(out_dir, REPORT_HTML), "w") as file:
        file.write(report.render_html(data))
    _write_json(os.path.join(out_dir, REPORT_JSON), data)

    fails = report.failures(data)
    if fails:
        for fail in fails:
            log.error("%s: %s", recipe.name, fail)
        raise VerificationError(
            f"{recipe.name}: FAILED its checks or its verification; nothing uploaded. "
            f"Report: {report_path}",
            fails,
        )
    _write_json(os.path.join(out_dir, PROVENANCE), provenance)
    log.info("%s: checks and verification passed (%s min)", recipe.name, provenance["minutes"])


def _publish(session: _Session, recipe: Recipe) -> None:
    """Upload a finished output; provenance.json goes last."""
    destination = session.destination(recipe)
    session.out_store.upload(session.local_dir(recipe), destination, last=(PROVENANCE,))
    log.info(
        "%s: done -> %s  (report: %s)", recipe.name, destination, join(destination, REPORT_MARKDOWN)
    )


def run(options: RunOptions) -> RunResult:
    """Quantize `options.src` with each of `options.recipes` and publish the outputs under `options.out`.

    A recipe whose output folder is complete is skipped, so running the same options again continues an
    interrupted run.

    Raises:
        UsageError          the request cannot be run as given. Its subclasses say why: ModelConfigError
                            (the model config does not describe the checkpoint), PlanError (the run does
                            not fit), OutputConflictError (an unfinished output is in the way).
        EngineError         a quantization step failed.
        VerificationError   an output failed its structure checks or its bit-wise verification.
    """
    if is_hf(options.src):
        raise UsageError(
            "hf:// sources are read-only here: download the checkpoint first (huggingface-cli "
            "download) and pass the local path"
        )
    work_dir = _work_dir(options)
    checked = _preflight(options, work_dir)
    if options.dry_run:
        return RunResult(checked, dry_run=True)
    recipes = preflight.select_recipes(checked.source.model, options.recipes)

    out_store = Store(options.out_profile)
    done = _already_done(recipes, options, work_dir, out_store)
    if len(done) < len(recipes):
        session = _open_session(options, checked, work_dir, out_store)
        if options.stage_inputs:
            _stage_inputs(session)
        for recipe in recipes:
            if recipe.name in done:
                continue
            if os.path.isfile(os.path.join(session.local_dir(recipe), PROVENANCE)):
                log.info("%s: finished locally, uploading", recipe.name)
            else:
                _quantize_and_verify(session, recipe)
            _publish(session, recipe)

    outcomes = []
    for recipe in recipes:
        destination = join(options.out, recipe.out)
        status = RecipeOutcome.ALREADY_DONE if recipe.name in done else RecipeOutcome.COMPLETED
        outcomes.append(
            RecipeOutcome(recipe.name, destination, status, join(destination, REPORT_MARKDOWN))
        )
    return RunResult(checked, tuple(outcomes))
