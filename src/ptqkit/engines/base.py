"""What every quantization engine provides, and what a run hands to it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ptqkit.hardware import Hardware, Plan, PlanRequest

if TYPE_CHECKING:
    from ptqkit.checkpoint import Checkpoint
    from ptqkit.config import Model, Recipe


@dataclass
class RunContext:
    """One run, as an engine sees it. Paths are local: remote inputs have been downloaded."""

    model: Model
    checkpoint_config: dict[str, Any]  # the source's config.json
    source_format: str
    source_dir: str
    work_dir: str
    plan: Plan
    calib_dir: str | None = None
    reference_index: str | None = None  # an index file whose tensor names the BF16 form must have
    calib_samples: int | None = None  # overrides of the recipe's calibration settings
    calib_seq: int | None = None
    batch_size: int | None = None
    bf16_dir: str = ""  # what the quantizer reads; set from Engine.prepare()


class Engine(ABC):
    """A way of quantizing: plans for the hardware, prepares the source, writes one output per recipe.

    To add an engine, subclass this in `ptqkit/engines/<name>/engine.py` and register it in
    `ptqkit/engines/__init__.py`. docs/architecture.md walks through it.
    """

    name: ClassVar[str]
    schemes: ClassVar[tuple[str, ...]]  # the schemes its recipes may use
    # A recipe's groups name modules (their weights are in "<name>.weight") or tensors (suffix "").
    weight_suffix: ClassVar[str] = ""

    def validate_recipe(self, recipe: Recipe) -> None:  # noqa: B027  optional: the default accepts all
        """Raise ValueError if `recipe` lacks what this engine needs. Called when a model config loads."""

    @abstractmethod
    def plan(self, hardware: Hardware, request: PlanRequest) -> Plan:
        """Device, batch size, workers and what the run needs; `Plan.errors` says what is short."""

    def prepare(self, ctx: RunContext) -> str:
        """Make the BF16 form of the source if needed. Returns the directory the quantizer reads."""
        return ctx.source_dir

    @abstractmethod
    def quantize(self, ctx: RunContext, recipe: Recipe, out_dir: str) -> dict[str, Any]:
        """Write the output of one recipe into `out_dir`.

        Returns what provenance.json records about it. The key "checks" holds the structure checks:
        a dict whose "fails" list is empty when the output has the structure the recipe asks for.
        """

    def check_output(
        self,
        source: Checkpoint,
        output: Checkpoint,
        model: Model,
        recipe: Recipe,
        checkpoint_config: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Structure checks of an existing output, for `ptq report`.

        None means the engine cannot re-run them from the two checkpoints alone; the report then shows the
        result recorded in the output's provenance.json.
        """
        return None
