"""The shape of a plan: how a run will use a machine, and why it cannot if it does not fit.

Each engine turns a `Hardware` and a `PlanRequest` into a `Plan` (see `ptqkit.engines`), so a run that does not
fit stops with the numbers instead of failing hours in.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ptqkit.hardware.machine import GIB, Hardware

DISK_MARGIN = 1.05  # free disk asked for, over the estimate

_FP8 = "fp8"


@dataclass(frozen=True)
class PlanRequest:
    """What a plan is for: the source checkpoint as stored, and the outputs quantized from it."""

    source_bytes: int
    source_format: str  # bf16 | fp8
    source_is_remote: bool  # a remote source is downloaded into the work directory first
    outputs: int = 1
    device: str = "auto"  # auto | cpu | cuda
    schemes: frozenset[str] = frozenset()  # the schemes the outputs are written in; empty: not said

    @property
    def bf16_bytes(self) -> int:
        """Size of the source in BF16: block-FP8 is 1 byte per weight, BF16 is 2."""
        return self.source_bytes * 2 if self.source_format == _FP8 else self.source_bytes


@dataclass(frozen=True)
class Plan:
    """How a run will use this machine, and why it cannot if `errors` is not empty."""

    device: str  # cpu | cuda
    batch_size: int | None  # calibration batch; 0 lets the quantizer size it; None: no calibration
    workers: int
    offload_gib: int  # RAM a GPU run may offload to (0 = none needed)
    need_ram: int  # bytes
    need_disk: int  # bytes
    notes: Sequence[str] = field(default_factory=tuple)
    errors: Sequence[str] = field(default_factory=tuple)

    @property
    def fits(self) -> bool:
        """Can the run start on this machine?"""
        return not self.errors

    def describe(self) -> str:
        """The plan in a few lines, with its notes and errors."""
        first = f"device {self.device}, {self.workers} workers"
        if self.batch_size is not None:
            first += f", calibration batch {self.batch_size or 'auto'}"
        if self.offload_gib:
            first += f", offloading up to {self.offload_gib} GiB to RAM"
        lines = [
            first,
            f"needs about {self.need_ram / GIB:.0f} GiB RAM and {self.need_disk / GIB:.0f} GiB disk",
        ]
        lines += [f"note: {note}" for note in self.notes]
        lines += [f"ERROR: {error}" for error in self.errors]
        return "\n".join(lines)


def with_disk_check(hardware: Hardware, plan: Plan) -> Plan:
    """`plan` with the disk margin added, and an error if the work directory has less free."""
    need_disk = int(plan.need_disk * DISK_MARGIN)
    errors = list(plan.errors)
    if hardware.disk_free < need_disk:
        errors.append(
            f"the work directory needs about {need_disk / GIB:.0f} GiB; "
            f"{hardware.disk_free / GIB:.0f} GiB is free"
        )
    return Plan(
        device=plan.device,
        batch_size=plan.batch_size,
        workers=plan.workers,
        offload_gib=plan.offload_gib,
        need_ram=plan.need_ram,
        need_disk=need_disk,
        notes=tuple(plan.notes),
        errors=tuple(errors),
    )
