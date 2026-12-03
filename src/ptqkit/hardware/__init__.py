"""The machine a run happens on, and the plan for using it.

machine   Hardware, detect(): CPUs, RAM, GPUs and free disk, within container limits
plan      PlanRequest, Plan: what a run needs and whether it fits
"""

from ptqkit.hardware.machine import GIB, Gpu, Hardware, detect
from ptqkit.hardware.plan import DISK_MARGIN, Plan, PlanRequest, with_disk_check

__all__ = [
    "DISK_MARGIN",
    "GIB",
    "Gpu",
    "Hardware",
    "Plan",
    "PlanRequest",
    "detect",
    "with_disk_check",
]
