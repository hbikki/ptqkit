"""What can be known before a run starts: the source, the model config's fit, the hardware and the plan.

`check()` is what `ptq doctor --src` prints and what `ptq run` does first. Everything here reads headers and
listings only, so it takes seconds, on a laptop too.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ptqkit import config, engines, hardware
from ptqkit.checkpoint import Checkpoint
from ptqkit.checkpoint.layout import CONFIG
from ptqkit.config import GroupFit, Model, Recipe
from ptqkit.errors import UsageError
from ptqkit.hardware import GIB, Hardware, Plan, PlanRequest
from ptqkit.storage import Store, is_remote, join


@dataclass(frozen=True)
class Source:
    """A source checkpoint, from its listing and its config.json."""

    uri: str
    model: Model
    checkpoint_config: dict[str, Any]
    format: str  # bf16 | fp8
    files: dict[str, int]  # relative path -> size

    @property
    def size(self) -> int:
        """Bytes of the checkpoint as stored."""
        return sum(self.files.values())


@dataclass(frozen=True)
class Preflight:
    """What `ptq doctor --src ...` answers: the machine, the source, the plan and the model config's fit."""

    hardware: Hardware
    source: Source
    recipes: tuple[str, ...]
    plan: Plan
    group_fit: dict[str, GroupFit] = field(default_factory=dict)
    config_errors: tuple[str, ...] = ()

    @property
    def fits(self) -> bool:
        """Can the run start: the plan fits and the model config describes the checkpoint."""
        return self.plan.fits and not self.config_errors

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready form, for agents and scripts."""
        return {
            **describe_hardware(self.hardware),
            "model": self.source.model.title,
            "engine": self.source.model.engine,
            "source_format": self.source.format,
            "source_gib": round(self.source.size / GIB, 1),
            "recipes": list(self.recipes),
            "plan": self.plan.describe(),
            "groups": {group: fit.to_dict() for group, fit in self.group_fit.items()},
            "config_errors": list(self.config_errors),
            "fits": self.fits,
        }


def describe_hardware(machine: Hardware) -> dict[str, Any]:
    """A machine in JSON-ready form."""
    return {"hardware": machine.describe(), "notes": list(machine.notes)}


def describe_source(src: str, model_name: str | None = None, profile: str | None = None) -> Source:
    """Identify a source checkpoint and the model config that describes it.

    Raises UsageError if `src` is not a checkpoint, no model config matches it, or its format is not one the
    model's engine reads.
    """
    store = Store(profile)
    files = store.list(src)
    if CONFIG not in files:
        raise UsageError(f"no {CONFIG} under {src}: not a Hugging Face checkpoint directory")
    checkpoint_config = json.loads(store.read(join(src, CONFIG)))
    model = config.find(checkpoint_config, model_name)
    source_format = config.source_format(checkpoint_config)
    if source_format not in model.source_formats:
        raise UsageError(
            f"{model.title} sources must be {' or '.join(model.source_formats)}; "
            f"this one is {source_format}"
        )
    return Source(src, model, checkpoint_config, source_format, files)


def select_recipes(model: Model, names: Sequence[str]) -> list[Recipe]:
    """The recipes called `names`, in that order. Raises UsageError for a name the model does not have."""
    unknown = [name for name in names if name not in model.recipes]
    if unknown:
        raise UsageError(
            f"{model.title} has no recipe {unknown}; it has {', '.join(model.recipes)}"
        )
    return [model.recipes[name] for name in names]


def config_fit(source: Source, profile: str | None = None) -> tuple[dict[str, GroupFit], list[str]]:
    """Does the model config describe this checkpoint? (the fit of each group, what is wrong).

    A config written for another layout would otherwise fail after the quantization, hours in.
    """
    tensor_names = Checkpoint(Store(profile), source.uri).weight_map
    fit = config.group_fit(source.model, source.checkpoint_config, tensor_names)
    problems = [fit[group].problem(group) for group in fit]
    return fit, [problem for problem in problems if problem]


def check(
    src: str,
    recipes: Sequence[str] = (),
    *,
    work: str = ".",
    device: str = "auto",
    model_name: str | None = None,
    src_profile: str | None = None,
) -> Preflight:
    """Whether and how quantizing `src` fits on this machine, and whether the model config describes it.

    recipes: the recipes to plan for; the model's first recipe when empty.
    work:    the work directory, for its free disk. It is not created.

    For the machine alone, without a source, use `ptqkit.hardware.detect()`.
    """
    machine = hardware.detect(work)
    source = describe_source(src, model_name, src_profile)
    names = list(recipes) or list(source.model.recipes)[:1]
    selected = select_recipes(source.model, names)
    # A derived recipe reuses finished outputs: it adds no quantization of its own to the plan.
    outputs = sum(1 for recipe in selected if not recipe.derive) or 1
    plan = engines.get(source.model.engine).plan(
        machine,
        PlanRequest(
            source_bytes=source.size,
            source_format=source.format,
            source_is_remote=is_remote(src),
            outputs=outputs,
            device=device,
            schemes=frozenset(scheme for recipe in selected for scheme in recipe.schemes),
        ),
    )
    fit, problems = config_fit(source, src_profile)
    return Preflight(machine, source, tuple(names), plan, fit, tuple(problems))
