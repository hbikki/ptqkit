"""The tools that answer directly: list the models, check a run, report on an output, smoke-test a server.

The functions are the tools: their names, parameters and docstrings are what an agent sees.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ptqkit import config, hardware, pipeline
from ptqkit.pipeline import preflight
from ptqkit.pipeline import smoke as smoke_test

_DEFAULT_REPORT_SAMPLES = 16


def list_models() -> dict[str, Any]:
    """The model families and recipes this build can quantize, with what each recipe does."""
    return {
        model.name: {
            "title": model.title,
            "engine": model.engine,
            "source_formats": list(model.source_formats),
            "serving": model.serving,
            "validated": model.validated.get("notes", ""),
            "recipes": {
                recipe.name: {
                    "title": recipe.title,
                    "output_folder": recipe.out,
                    "calibrated": recipe.calibrated,
                    "needs": asdict(recipe.derive) if recipe.derive else None,
                }
                for recipe in model.recipes.values()
            },
        }
        for model in config.load_all().values()
    }


def doctor(
    src: str = "",
    recipes: list[str] | None = None,
    *,
    work: str = ".",
    device: str = "auto",
    src_profile: str = "",
    model: str = "",
) -> dict[str, Any]:
    """This machine's CPUs, RAM, GPUs and free disk. With `src` (local path, s3:// or hf://), also the plan for
    quantizing it (device, batch size, RAM and disk needed), whether the model config's groups exist in the
    checkpoint, and whether the run fits. `model` is a name from list_models or the path of a model config file;
    empty finds it from the checkpoint."""
    if not src:
        return preflight.describe_hardware(hardware.detect(work))
    checked = preflight.check(
        src,
        recipes or (),
        work=work,
        device=device,
        model_name=model or None,
        src_profile=src_profile or None,
    )
    return checked.to_dict()


def report(
    src: str,
    ckpt: str,
    recipe: str,
    *,
    samples: int = _DEFAULT_REPORT_SAMPLES,
    verify: bool = True,
    src_profile: str = "",
    ckpt_profile: str = "",
    model: str = "",
    html: str = "",
) -> dict[str, Any]:
    """Before/after report of a quantized checkpoint `ckpt` against the BF16 checkpoint `src` it was made
    from: tensor groups, dtypes, shapes, sizes, scale statistics, and (verify=True) a bit-wise comparison that
    re-derives quantized weights from the source. Paths are local, s3:// or hf://. Returns the data and a
    Markdown rendering. `html` is a local file path: if given, the report is also written there as one
    self-contained HTML page for a person to open."""
    inspection = pipeline.inspect_output(
        src,
        ckpt,
        recipe,
        model_name=model or None,
        src_profile=src_profile or None,
        ckpt_profile=ckpt_profile or None,
        samples=samples,
        full=False,
        with_verify=verify,
    )
    data = inspection.data
    if html:
        with open(html, "w") as file:
            file.write(inspection.html)
    return {
        "ok": inspection.passed,
        "html": html or None,
        "fails": inspection.failures,
        "totals": data["totals"],
        "by_group": data["by_role"],
        "scales": data["scales"],
        "verify": data["verify"],
        "markdown": inspection.markdown,
    }


def smoke(url: str, served_model: str, effort: str = "") -> dict[str, Any]:
    """Sanity test of an OpenAI-compatible endpoint serving a checkpoint: arithmetic, a tool call and an exact
    echo, each with a known answer."""
    return smoke_test.run(url, served_model, effort or None)
