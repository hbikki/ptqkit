"""What each `ptq` command does: call the pipeline, print the result, return the exit code."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from ptqkit import config, hardware, pipeline
from ptqkit.pipeline import RunOptions, preflight

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_STARTED = 2

# `ptq list`: the narrowest its name and folder columns get.
_LIST_NAME_WIDTH = 8
_LIST_FOLDER_WIDTH = 12


def list_models(args: argparse.Namespace) -> int:
    """`ptq list`: the models and recipes, or one config file."""
    models = [config.load(args.model)] if args.model else list(config.load_all().values())
    for model in models:
        formats = ", ".join(model.source_formats)
        print(f"{model.name}: {model.title}   engine {model.engine}, sources {formats}")
        recipes = model.recipes.values()
        name_width = max(_LIST_NAME_WIDTH, *(len(recipe.name) for recipe in recipes))
        folder_width = max(_LIST_FOLDER_WIDTH, *(len(recipe.out) + 1 for recipe in recipes))
        for recipe in recipes:
            folder = recipe.out + "/"
            print(f"    {recipe.name:{name_width}s} -> {folder:{folder_width}s} {recipe.title}")
        if model.serving:
            print(f"    serve:   {model.serving}")
    return EXIT_OK


def _print_hardware(machine: hardware.Hardware) -> None:
    print("hardware:", machine.describe())
    for note in machine.notes:
        print("note:", note)


def doctor(args: argparse.Namespace) -> int:
    """`ptq doctor`: the hardware and, with --src, whether the run fits. Exit code 2 if it does not."""
    if not args.src:
        _print_hardware(hardware.detect(args.work))
        return EXIT_OK
    checked = preflight.check(
        args.src,
        args.recipe or (),
        work=args.work,
        device=args.device,
        model_name=args.model,
        src_profile=args.src_profile,
    )
    _print_hardware(checked.hardware)
    source = checked.source
    size_gib = round(source.size / 2**30, 1)
    print(
        f"{source.model.title} ({source.format}, {size_gib} GiB), "
        f"recipes {' '.join(checked.recipes)}"
    )
    for group, fit in checked.group_fit.items():
        state = "all in the checkpoint" if fit.all_present else "MISMATCH"
        print(f"group {group}: {fit.names:,} names, {state}")
    for problem in checked.config_errors:
        print("ERROR: model config:", problem)
    print(checked.plan.describe())
    return EXIT_OK if checked.fits else EXIT_NOT_STARTED


def run(args: argparse.Namespace) -> int:
    """`ptq run`: quantize, verify, report, publish. Prints one line per recipe."""
    result = pipeline.run(
        RunOptions(
            src=args.src,
            out=args.out,
            recipes=tuple(args.recipe),
            model=args.model,
            work=args.work,
            calib=args.calib,
            device=args.device,
            calib_samples=args.calib_samples,
            calib_seq=args.calib_seq,
            batch_size=args.batch_size,
            src_profile=args.src_profile,
            out_profile=args.out_profile,
            calib_profile=args.calib_profile,
            stage_inputs=args.stage_inputs,
            ref_index=args.ref_index,
            verify_samples=args.verify_samples,
            verify_full=args.verify_full,
            dry_run=args.dry_run,
            force=args.force,
        )
    )
    if result.dry_run:
        print(result.preflight.plan.describe())
    for outcome in result.outcomes:
        print(f"{outcome.recipe}: {outcome.status} -> {outcome.destination}")
        print(f"{outcome.recipe}: report {outcome.report}")
        if outcome.status == outcome.COMPLETED:
            print(f"{outcome.recipe}: page   {outcome.page}")
    return EXIT_OK


def report(args: argparse.Namespace) -> int:
    """`ptq report`: the report of an existing output, printed or written to files. Exit code 1 if it fails."""
    inspection = pipeline.inspect_output(
        args.src,
        args.ckpt,
        args.recipe,
        model_name=args.model,
        src_profile=args.src_profile,
        ckpt_profile=args.ckpt_profile,
        samples=args.samples,
        full=args.full,
        with_verify=not args.no_verify,
    )
    renderings: tuple[tuple[str | None, Callable[[], str]], ...] = (
        (args.out, lambda: inspection.markdown),
        (args.html, lambda: inspection.html),
        (args.json, lambda: json.dumps(inspection.data, indent=1)),
    )
    wrote_a_file = False
    for path, render in renderings:
        if path:
            with open(path, "w") as file:
                file.write(render())
            print(f"wrote {path}")
            wrote_a_file = True
    if not wrote_a_file:
        print(inspection.markdown)
    return EXIT_OK if inspection.passed else EXIT_FAILED


def smoke(args: argparse.Namespace) -> int:
    """`ptq smoke`: three requests to a served checkpoint. Exit code 1 if any fails."""
    from ptqkit.pipeline import smoke as smoke_test

    result = smoke_test.run(args.url, args.served_model, args.effort, args.timeout)
    for case in result["cases"]:
        verdict = "PASS" if case["ok"] else "FAIL"
        print(f"{verdict}  {case['name']:5s} {case['seconds']:6.1f}s  {case['detail']}")
    return EXIT_OK if result["ok"] else EXIT_FAILED


def mcp(_args: argparse.Namespace) -> int:
    """`ptq mcp`: serve the same operations over MCP until the client disconnects."""
    from ptqkit import mcp_server

    mcp_server.main()
    return EXIT_OK
