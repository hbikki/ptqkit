"""The errors ptqkit raises on purpose.

Each one carries a message a person can act on. The `ptq` command prints the message and exits with the error's
`exit_code`; a program that imports ptqkit catches `PtqError` (or one of its subclasses).

Exit codes of the `ptq` command:

    0   success
    1   the run was started and failed: an engine step, a structure check or the bit-wise verification
    2   nothing was started: the request, the model config or this machine does not allow it
"""

from __future__ import annotations


class PtqError(Exception):
    """Base of every error ptqkit raises on purpose."""

    exit_code = 1


class UsageError(PtqError):
    """The request cannot be carried out as given: an unknown recipe, a path that is not a checkpoint."""

    exit_code = 2


class ModelConfigError(UsageError, ValueError):
    """A model config file is invalid, or does not describe the checkpoint it is used with."""


class PlanError(UsageError):
    """The run does not fit on this machine."""


class OutputConflictError(UsageError):
    """The output location holds files of an unfinished run. They are never overwritten."""


class EngineError(PtqError):
    """A quantization step failed, or the engine's tools are not installed."""


class StorageError(PtqError):
    """A copy to or from storage did not arrive whole."""


class VerificationError(PtqError):
    """An output failed its structure checks or its bit-wise verification. It is not uploaded."""

    def __init__(self, message: str, failures: list[str] | None = None) -> None:
        super().__init__(message)
        self.failures = list(failures or [])
