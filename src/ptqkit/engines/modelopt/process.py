"""Run one step of the engine as a child process, with its output in the log."""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Mapping, Sequence

from ptqkit.errors import EngineError

log = logging.getLogger(__name__)


def run_logged(
    command: Sequence[str], log_path: str | None = None, env: Mapping[str, str] | None = None
) -> None:
    """Run `command`, sending each line it prints to the log and, with `log_path`, to that file.

    Raises EngineError if it exits with a non-zero status.
    """
    with (
        subprocess.Popen(
            list(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        ) as process,
        open(log_path or os.devnull, "w") as log_file,
    ):
        for line in process.stdout or ():
            log_file.write(line)
            log.info("%s", line.rstrip("\n"))
    if process.returncode:
        raise EngineError(f"FAILED ({process.returncode}): {' '.join(map(str, command[:4]))} ...")


def output_of(command: Sequence[str]) -> str:
    """What `command` prints, stripped; an empty string if it cannot run or fails."""
    try:
        result = subprocess.run(list(command), capture_output=True, text=True, check=False)
    except OSError:
        return ""
    return result.stdout.strip()
