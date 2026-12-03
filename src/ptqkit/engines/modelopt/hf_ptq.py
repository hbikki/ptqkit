"""ModelOpt's hf_ptq example script: where it is, its CPU copy, and the calibration data it reads.

Needs NVIDIA ModelOpt checked out at $MODELOPT_HOME (default /opt/Model-Optimizer, as in the image) for its
examples/hf_ptq/hf_ptq.py, and torch + transformers able to load the model.

On CPU, hf_ptq.py refuses to start without CUDA and starts an NVML monitor, so a patched copy drops those two
lines and installs `cuda_div_semantics` first: without it about 20% of the weight_scale_2 values of a CPU export
are 1 ULP off a GPU export. With it, CPU and GPU exports are byte-identical (measured on GLM-5.2).
"""

from __future__ import annotations

import glob
import hashlib
import os
import sys
from typing import TYPE_CHECKING, Any, NamedTuple

from ptqkit.engines.modelopt.process import output_of
from ptqkit.errors import EngineError

if TYPE_CHECKING:
    from ptqkit.config import Calibration

MODELOPT_HOME_ENV = "MODELOPT_HOME"
DEFAULT_MODELOPT_HOME = "/opt/Model-Optimizer"
HUB = "Hugging Face Hub"
REVISION_FILE = "_REVISION"  # in a staged dataset directory: the revision it was downloaded at

_SCRIPT = ("examples", "hf_ptq", "hf_ptq.py")
_CPU_SCRIPT = "hf_ptq_cpu.py"
# The two lines of hf_ptq.py that keep it from running on CPU, and what replaces them.
_CUDA_CHECK = (
    "    if not torch.cuda.is_available():\n"
    '        raise OSError("GPU is required for inference.")\n'
)
_CUDA_CHECK_REMOVED = "    # ptqkit: CUDA check removed for --device cpu\n"
_MONITOR = "            launch_memory_monitor()\n"
_MONITOR_REMOVED = "            pass  # ptqkit: NVML memory monitor disabled for --device cpu\n"
_SHIM = (
    "import ptqkit.engines.modelopt.cuda_div_semantics as _ptqkit_division\n"
    "_ptqkit_division.install()  # ptqkit: GPU-identical scalar division on CPU\n"
)
_HASH_CHUNK = 1 << 24


def modelopt_home() -> str:
    """Where the ModelOpt checkout is: $MODELOPT_HOME, or the image's location."""
    return os.environ.get(MODELOPT_HOME_ENV, DEFAULT_MODELOPT_HOME)


def versions() -> dict[str, str]:
    """The installed ModelOpt version and the commit of its checkout, for provenance.json."""
    return {
        "modelopt": output_of(
            [sys.executable, "-c", "import modelopt; print(modelopt.__version__)"]
        ),
        "modelopt_sha": output_of(["git", "-C", modelopt_home(), "rev-parse", "HEAD"]),
    }


def _cpu_source(original: str) -> str:
    """hf_ptq.py's source, patched to run without CUDA."""
    if original.count(_CUDA_CHECK) != 1 or original.count(_MONITOR) != 1:
        raise EngineError(
            "hf_ptq.py changed upstream: re-check the two lines the CPU patch removes "
            "(ptqkit/engines/modelopt/hf_ptq.py)"
        )
    patched = original.replace(_CUDA_CHECK, _CUDA_CHECK_REMOVED).replace(_MONITOR, _MONITOR_REMOVED)
    first_import = patched.index("\nimport ") + 1
    return patched[:first_import] + _SHIM + patched[first_import:]


def script(device: str) -> str:
    """The path of the hf_ptq script for `device`. On CPU, the patched copy, written if it is not there."""
    original = os.path.join(modelopt_home(), *_SCRIPT)
    if not os.path.isfile(original):
        raise EngineError(
            f"no ModelOpt checkout at {modelopt_home()} (set {MODELOPT_HOME_ENV}); "
            "the ptqkit image has one"
        )
    if device != "cpu":
        return original
    with open(original) as file:
        patched = _cpu_source(file.read())
    # beside: it imports neighbours
    cpu_script = os.path.join(os.path.dirname(original), _CPU_SCRIPT)
    current = None
    if os.path.isfile(cpu_script):
        with open(cpu_script) as file:
            current = file.read()
    if current != patched:  # an up-to-date copy is left alone, so a read-only checkout works
        with open(cpu_script, "w") as file:
            file.write(patched)
    return cpu_script


class ResolvedCalibration(NamedTuple):
    # what hf_ptq's --dataset gets: a local path or a ModelOpt dataset name, per dataset
    """The calibration datasets of a recipe, as hf_ptq takes them."""

    datasets: list[str]
    offline: bool  # every dataset was found locally: the Hugging Face Hub is not needed
    # for provenance.json: where each dataset came from, with its hash or revision
    record: dict[str, Any]


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_dataset(calib_dir: str, name: str) -> str | None:
    """A dataset under calib_dir: a directory named after it, or the first <name>*.jsonl."""
    directory = os.path.join(calib_dir, name)
    if os.path.isdir(directory):
        return directory
    files = sorted(glob.glob(os.path.join(calib_dir, name + "*.jsonl")))
    return files[0] if files else None


def resolve_calibration(calibration: Calibration, calib_dir: str | None) -> ResolvedCalibration:
    """Each dataset of a recipe as a local path under `calib_dir`, else its ModelOpt dataset name.

    hf_ptq downloads a dataset given by name from the Hugging Face Hub.
    """
    datasets: list[str] = []
    record: dict[str, Any] = {}
    offline = True
    for name in calibration.datasets:
        path = _local_dataset(calib_dir, name) if calib_dir else None
        if path is None:
            offline = False
            record[name] = HUB
        elif os.path.isdir(path):
            revision_file = os.path.join(path, REVISION_FILE)
            revision = None
            if os.path.isfile(revision_file):
                with open(revision_file) as file:
                    revision = file.read().strip()
            record[name] = {"path": path, "revision": revision}
        else:
            record[name] = {"path": path, "sha256": _sha256(path)}
        datasets.append(path or name)
    return ResolvedCalibration(datasets, offline, record)
