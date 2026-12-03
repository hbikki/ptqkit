"""The tools for a run, which takes hours: start it in the background, then ask how it is doing.

The functions are the tools: their names, parameters and docstrings are what an agent sees.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

from ptqkit.checkpoint.layout import PROVENANCE
from ptqkit.errors import EngineError, UsageError
from ptqkit.pipeline import preflight

STATE_FILE = "ptq-run.json"
LOG_FILE = "ptq-run.log"

_DEFAULT_LOG_TAIL = 30
_FAILURE_MARKER = "FAILED"
_LINES_SEARCHED_FOR_FAILURE = 200

# pid -> the run this server started. Polling the handle reaps the process and gives its exit code.
_children: dict[int, subprocess.Popen[bytes]] = {}


def _process_state(pid: int) -> tuple[bool, int | None]:
    """(running, exit code or None).

    A finished child that nobody waited for still answers kill(pid, 0), so a run this server started is asked
    through its handle; any other pid is only probed.
    """
    child = _children.get(pid)
    if child is not None:
        code = child.poll()
        return code is None, code
    try:
        os.kill(pid, 0)
    except OSError:
        return False, None
    return True, None


def run_start(
    src: str,
    out: str,
    recipes: list[str],
    work: str,
    *,
    calib: str = "",
    device: str = "auto",
    src_profile: str = "",
    out_profile: str = "",
    stage_inputs: bool = False,
    model: str = "",
) -> dict[str, Any]:
    """Start quantizing `src` into `out` (local paths or s3://) with the named recipes, in the background.
    `work` is a local scratch directory; its ptq-run.log and ptq-run.json track the run. Refuses to start if the
    plan says the run does not fit on this machine. Returns the process id and the log path."""
    checked = preflight.check(
        src,
        recipes,
        work=work,
        device=device,
        model_name=model or None,
        src_profile=src_profile or None,
    )
    summary = checked.to_dict()
    if not checked.fits:
        return {
            "started": False,
            "plan": summary["plan"],
            "hardware": summary["hardware"],
            "config_errors": summary["config_errors"],
        }
    os.makedirs(work, exist_ok=True)
    command = [sys.executable, "-m", "ptqkit", "run", "--src", src, "--out", out]
    command += ["--work", work, "--device", device]
    for recipe in recipes:
        command += ["--recipe", recipe]
    optional = {
        "--calib": calib,
        "--src-profile": src_profile,
        "--out-profile": out_profile,
        "--model": model,
    }
    for flag, value in optional.items():
        if value:
            command += [flag, value]
    if stage_inputs:
        command.append("--stage-inputs")
    log_path = os.path.join(work, LOG_FILE)
    # The child keeps its own handle on the log; this one is closed as soon as the child has started.
    with open(log_path, "ab") as log_file:
        try:
            child = subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as error:
            raise EngineError(f"could not start the run: {error}") from error
    _children[child.pid] = child
    state = {"pid": child.pid, "cmd": command, "out": out, "recipes": recipes}
    with open(os.path.join(work, STATE_FILE), "w") as file:
        json.dump(state, file)
    return {"started": True, "pid": child.pid, "log": log_path, "plan": summary["plan"]}


def run_status(work: str, tail: int = _DEFAULT_LOG_TAIL) -> dict[str, Any]:
    """State of the run started in `work`: running or exited (with its exit code when this server started it: 0 is
    success, 1 a run that failed, 2 a run that could not start), the last lines of its log, and which outputs are
    complete (have provenance.json)."""
    state_path = os.path.join(work, STATE_FILE)
    if not os.path.isfile(state_path):
        raise UsageError(f"no run was started in {work} (no {STATE_FILE} there)")
    with open(state_path) as file:
        state = json.load(file)
    running, exit_code = _process_state(state["pid"])
    with open(os.path.join(work, LOG_FILE), errors="replace") as file:
        lines = file.read().splitlines()
    finished = [
        name
        for name in sorted(os.listdir(work))
        if os.path.isfile(os.path.join(work, name, PROVENANCE))
    ]
    if exit_code is not None:
        failed = exit_code != 0
    else:  # not this server's child: the log tells the outcome
        recent = lines[-_LINES_SEARCHED_FOR_FAILURE:]
        failed = not running and any(_FAILURE_MARKER in line for line in recent)
    return {
        "running": running,
        "pid": state["pid"],
        "exit_code": exit_code,
        "failed": failed,
        "finished_locally": finished,
        "log_tail": lines[-tail:],
    }
