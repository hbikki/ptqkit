"""What goes into a run and what comes out of the pipeline's operations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ptqkit import report, verification
from ptqkit.checkpoint.layout import (
    REPORT_HTML,
)
from ptqkit.pipeline.preflight import Preflight
from ptqkit.storage import join

# The fields of provenance.json shown in the report's header.
HEADER_FIELDS = ("tool", "finished_utc", "device", "hardware")


@dataclass(frozen=True)
class RunOptions:
    """The options of `ptq run`. Every path is a local directory or an s3:// prefix.

    src             the source checkpoint
    out             where the outputs go: <out>/<recipe folder>/ per recipe
    recipes         the recipes to run, in order
    model           a model name, or the path of a model config; None: found from the source's config.json
    work            local scratch directory; None: `out` if it is local, else ./ptq-work
    calib           calibration data directory; datasets not found there come from the Hugging Face Hub
    device          auto, cpu or cuda
    calib_samples   calibrated recipes: samples per dataset, instead of the recipe's
    calib_seq       calibration sequence length, instead of the recipe's
    batch_size      calibrated recipes: batch size, instead of the plan's
    src_profile     AWS profile that reads `src`
    out_profile     AWS profile that writes `out`
    calib_profile   AWS profile that reads `calib`; None: `out_profile`
    stage_inputs    also keep the source (and its BF16 form) under `out`
    ref_index       an index file whose tensor names the BF16 form of the source must have
    verify_samples  quantized modules compared per scheme; 0 compares all
    verify_full     compare every byte of every unchanged tensor
    dry_run         plan and stop
    force           run even if the plan says it does not fit
    """

    src: str
    out: str
    recipes: Sequence[str]
    model: str | None = None
    work: str | None = None
    calib: str | None = None
    device: str = "auto"
    calib_samples: int | None = None
    calib_seq: int | None = None
    batch_size: int | None = None
    src_profile: str | None = None
    out_profile: str | None = None
    calib_profile: str | None = None
    stage_inputs: bool = False
    ref_index: str | None = None
    verify_samples: int = verification.DEFAULT_SAMPLES
    verify_full: bool = False
    dry_run: bool = False
    force: bool = False


@dataclass(frozen=True)
class RecipeOutcome:
    """What happened to one recipe of a run."""

    recipe: str
    destination: str  # the output folder
    status: str  # COMPLETED | ALREADY_DONE
    report: str  # where its REPORT.md is

    COMPLETED = "completed"
    ALREADY_DONE = "done already"

    @property
    def page(self) -> str:
        """Where its REPORT.html is. An output made by an older version does not have one."""
        return join(self.destination, REPORT_HTML)


@dataclass(frozen=True)
class RunResult:
    """What `run()` returns: the plan it made and the outcome of each recipe."""

    preflight: Preflight
    outcomes: tuple[RecipeOutcome, ...] = ()
    dry_run: bool = False


@dataclass(frozen=True)
class Inspection:
    """The before/after report of an existing output."""

    data: dict[str, Any]  # what report.json holds
    markdown: str  # what REPORT.md holds

    @property
    def html(self) -> str:
        """The report as one self-contained HTML page: what REPORT.html holds."""
        return report.render_html(self.data)

    @property
    def failures(self) -> list[str]:
        """Everything the report says is wrong."""
        return report.failures(self.data)

    @property
    def passed(self) -> bool:
        """Did the verification and the structure checks pass?"""
        return not self.failures
