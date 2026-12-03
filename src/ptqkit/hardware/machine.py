"""What this machine has: CPUs, RAM, GPUs and free disk.

Detection honours container limits: inside a pod the cgroup's CPU and memory limits are the real budget, not the
host's.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

GIB = 2**30

_CGROUP_ROOT = "/sys/fs/cgroup"
_CGROUP_V1_UNLIMITED = 1 << 60  # v1 reports a huge number when there is no memory limit
_GPU_HIDDEN_VALUES = ("", "void", "none", "-1")
_NVIDIA_SMI_TIMEOUT_SECONDS = 30


class Gpu(NamedTuple):
    """One visible GPU."""

    name: str
    memory: int  # bytes


@dataclass(frozen=True)
class Hardware:
    """What a machine offers a run."""

    cpus: int
    ram: int  # bytes usable by this process (the cgroup limit if lower than physical)
    gpus: Sequence[Gpu]
    disk_free: int  # bytes free under the work directory
    notes: Sequence[str] = ()

    @property
    def gpu_memory(self) -> int:
        """Memory of all GPUs together, in bytes."""
        return sum(gpu.memory for gpu in self.gpus)

    def describe(self) -> str:
        """One line for logs and reports."""
        gpus = "none"
        if self.gpus:
            gpus = f"{len(self.gpus)} x {self.gpus[0].name} ({self.gpu_memory / GIB:.0f} GiB total)"
        return (
            f"{self.cpus} CPUs, {self.ram / GIB:.0f} GiB RAM, GPUs: {gpus}, "
            f"{self.disk_free / GIB:.0f} GiB free disk"
        )


def _read_tokens(path: str) -> list[str] | None:
    """The whitespace-separated fields of a small file, or None if it cannot be read."""
    try:
        with open(path) as file:
            return file.read().split()
    except OSError:
        return None


def _cgroup_cpus(root: str) -> int | None:
    v2 = _read_tokens(f"{root}/cpu.max")  # "<quota> <period>" or "max <period>"
    if v2 and v2[0] != "max":
        return max(1, math.ceil(int(v2[0]) / int(v2[1])))
    quota = _read_tokens(f"{root}/cpu/cpu.cfs_quota_us")
    period = _read_tokens(f"{root}/cpu/cpu.cfs_period_us")
    if quota and period and int(quota[0]) > 0:
        return max(1, math.ceil(int(quota[0]) / int(period[0])))
    return None


def _cgroup_ram(root: str) -> int | None:
    for path in (f"{root}/memory.max", f"{root}/memory/memory.limit_in_bytes"):
        value = _read_tokens(path)
        if value and value[0] != "max" and int(value[0]) < _CGROUP_V1_UNLIMITED:
            return int(value[0])
    return None


def _gpus() -> tuple[list[Gpu], str | None]:
    """(visible GPUs, a note when they could not be listed)."""
    for variable in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if os.environ.get(variable) in _GPU_HIDDEN_VALUES:
            return [], f"GPUs hidden by {variable}"
    if not shutil.which("nvidia-smi"):
        return [], None
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT_SECONDS,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError) as error:
        return [], f"nvidia-smi failed: {error}"
    gpus = []
    for line in listing.strip().splitlines():
        name, _, mebibytes = line.rpartition(",")
        gpus.append(Gpu(name.strip(), int(float(mebibytes)) * 2**20))
    return gpus, None


def _existing_parent(path: str) -> str:
    """The deepest directory of `path` that exists: where a directory not made yet would be created."""
    probe = os.path.abspath(path)
    while not os.path.isdir(probe):
        probe = os.path.dirname(probe)
    return probe


def detect(work_dir: str = ".", cgroup_root: str = _CGROUP_ROOT) -> Hardware:
    """CPUs, RAM, GPUs and the free disk under `work_dir`, within this container's limits."""
    notes = []
    affinity = getattr(os, "sched_getaffinity", None)  # Linux: the CPUs this process may run on
    cpus = len(affinity(0)) if affinity else os.cpu_count() or 1
    cpu_limit = _cgroup_cpus(cgroup_root)
    if cpu_limit and cpu_limit < cpus:
        notes.append(f"CPU limit of the container: {cpu_limit} of the host's {cpus}")
        cpus = cpu_limit
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    ram_limit = _cgroup_ram(cgroup_root)
    if ram_limit and ram_limit < ram:
        notes.append(
            f"memory limit of the container: {ram_limit / GIB:.0f} GiB of the host's {ram / GIB:.0f}"
        )
        ram = ram_limit
    gpus, gpu_note = _gpus()
    if gpu_note:
        notes.append(gpu_note)
    disk_free = shutil.disk_usage(_existing_parent(work_dir)).free
    return Hardware(cpus, ram, gpus, disk_free, tuple(notes))
