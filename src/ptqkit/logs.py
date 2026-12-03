"""Logging for ptqkit.

Library code logs to the "ptqkit" logger and never prints. The `ptq` command calls `configure()`, which sends that
log to stderr with UTC timestamps, so stdout holds only a command's result (a report, a plan, a list). A program
that imports ptqkit configures logging itself, or not at all.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import TextIO

ROOT = "ptqkit"


class _UtcFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created))
        level = "" if record.levelno == logging.INFO else f"{record.levelname}: "
        return f"{stamp} {level}{record.getMessage()}"


def configure(verbosity: int = 0, stream: TextIO | None = None) -> None:
    """Send the ptqkit log to `stream` (default stderr).

    verbosity: -1 warnings and errors only, 0 progress (the default), 1 debug detail.
    Calling it again replaces the previous handler, so it follows a changed sys.stderr.
    """
    logger = logging.getLogger(ROOT)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(_UtcFormatter())
    logger.addHandler(handler)
    logger.setLevel({-1: logging.WARNING, 0: logging.INFO}.get(verbosity, logging.DEBUG))
    logger.propagate = False
