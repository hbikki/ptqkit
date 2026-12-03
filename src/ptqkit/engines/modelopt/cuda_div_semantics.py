"""Make CPU tensor-by-Python-scalar division follow PyTorch's CUDA semantics.

PyTorch's CUDA true-divide kernel, when the divisor is a CPU scalar (a Python number), computes `a * (1 / b)`
with the reciprocal in the op-math type (float32 for float32/bf16/fp16); the CPU kernel divides exactly.
ModelOpt's NVFP4 export computes `weight_scale_2 = amax / (6 * 448)` this way, so a CPU export differs from a GPU
export by 1 ULP in ~20% of weight_scale_2 values (and the block scales / FP4 codes derived from them).
Measured on GLM-5.2: NVIDIA's release == amax * float32(1/2688); plain CPU == amax / 2688.

`install()` patches torch for the whole process. It is called only by the CPU copy of ModelOpt's hf_ptq script
(see hf_ptq.py), never in the ptq command's own process. Tensor-by-tensor division is unchanged (both devices
divide exactly), as is everything on integer, complex and float64 tensors.
"""

from __future__ import annotations

import numbers
from typing import Any

import torch

_FLOATS = (torch.float32, torch.bfloat16, torch.float16)
_INSTALLED_FLAG = "_ptqkit_cuda_scalar_division"  # set on the torch module, where the patch lives


def _is_scalar(divisor: Any) -> bool:
    return isinstance(divisor, numbers.Real) and not isinstance(divisor, bool)


def _reciprocal(divisor: Any) -> torch.Tensor:
    # float32 reciprocal, as CUDA's opmath_t(1) / opmath_t(b)
    one = torch.tensor(1.0, dtype=torch.float32)
    return one / torch.tensor(float(divisor), dtype=torch.float32)


def _applies(tensor: Any, divisor: Any, rounding_mode: str | None = None) -> bool:
    return (
        rounding_mode is None
        and isinstance(tensor, torch.Tensor)
        and tensor.device.type == "cpu"
        and tensor.dtype in _FLOATS
        and _is_scalar(divisor)
    )


def _multiply(tensor: torch.Tensor, divisor: Any) -> torch.Tensor:
    inverse = _reciprocal(divisor)
    if tensor.dtype == torch.float32:
        return tensor * inverse
    return (tensor.float() * inverse).to(tensor.dtype)  # opmath float32, rounded once to the dtype


def _operator(original: Any, in_place: bool) -> Any:
    """`tensor / divisor` (or `tensor /= divisor`), in place of `original`."""

    def divide(tensor: Any, divisor: Any) -> Any:
        if not _applies(tensor, divisor):
            return original(tensor, divisor)
        result = _multiply(tensor, divisor)
        return tensor.copy_(result) if in_place else result

    return divide


def _method(original: Any, in_place: bool) -> Any:
    """`tensor.div(divisor)` (or `tensor.div_(divisor)`), in place of `original`."""

    def divide(tensor: Any, divisor: Any, *, rounding_mode: str | None = None) -> Any:
        if not _applies(tensor, divisor, rounding_mode):
            return original(tensor, divisor, rounding_mode=rounding_mode)
        result = _multiply(tensor, divisor)
        return tensor.copy_(result) if in_place else result

    return divide


def _function(original: Any) -> Any:
    """`torch.div(tensor, divisor)`, in place of `original`."""

    def divide(
        tensor: Any, divisor: Any, *, rounding_mode: str | None = None, out: Any = None
    ) -> Any:
        if _applies(tensor, divisor, rounding_mode):
            result = _multiply(tensor, divisor)
            # out=: the result in the tensor's dtype, then cast into out, as PyTorch defines it for every
            # device
            return result if out is None else out.resize_(result.shape).copy_(result)
        if out is None:
            return original(tensor, divisor, rounding_mode=rounding_mode)
        return original(tensor, divisor, rounding_mode=rounding_mode, out=out)

    return divide


def install() -> None:
    """Patch torch's division for this process. Calling it again does nothing."""
    if getattr(torch, _INSTALLED_FLAG, False):
        return
    setattr(torch, _INSTALLED_FLAG, True)

    torch.Tensor.__truediv__ = _operator(torch.Tensor.__truediv__, in_place=False)
    torch.Tensor.__itruediv__ = _operator(torch.Tensor.__itruediv__, in_place=True)
    torch.Tensor.div = _method(torch.Tensor.div, in_place=False)
    torch.Tensor.div_ = _method(torch.Tensor.div_, in_place=True)
    torch.div = torch.true_divide = _function(torch.div)
    print("ptqkit: CUDA scalar-division semantics enabled for CPU tensors")
