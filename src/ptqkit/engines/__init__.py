"""Quantization engines, by name.

    modelopt      NVIDIA ModelOpt's hf_ptq with a recipe file, then a postprocess: NVFP4 and FP8, calibrated or not
    weight_only   MXFP4 or NVFP4 of fused expert tensors from the weights alone, built in, numpy only

An engine's code is imported the first time it is asked for, so naming one costs nothing until it is used.
"""

from __future__ import annotations

import importlib

from ptqkit.engines.base import Engine, RunContext
from ptqkit.hardware import PlanRequest

__all__ = ["Engine", "PlanRequest", "RunContext", "get", "names"]

# name -> "module:class"
_ENGINES = {
    "modelopt": "ptqkit.engines.modelopt.engine:ModelOptEngine",
    "weight_only": "ptqkit.engines.weight_only.engine:WeightOnlyEngine",
}
_instances: dict[str, Engine] = {}


def names() -> tuple[str, ...]:
    """The engines a model config may name."""
    return tuple(_ENGINES)


def get(name: str) -> Engine:
    """The engine called `name`. Raises KeyError for a name that is not registered."""
    if name not in _instances:
        module_name, _, class_name = _ENGINES[name].partition(":")
        engine_class = getattr(importlib.import_module(module_name), class_name)
        _instances[name] = engine_class()
    return _instances[name]
