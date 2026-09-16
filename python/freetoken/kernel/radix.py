from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from .utils import load_aot

if TYPE_CHECKING:
    from tvm_ffi import Module


@functools.cache
def _load_radix_module() -> "Module | None":
    # Purely a CPU speed optimization (prefix-cache lookups on long token sequences),
    # not a GPU-vendor concern -- but the native build can fail for reasons unrelated
    # to CUDA/XPU at all (a broken/partial MSVC toolchain: missing vswhere.exe, a ninja
    # failure, etc.). Fall back to the pure-Python/Torch implementation below rather
    # than taking down engine startup over a CPU micro-optimization.
    try:
        return load_aot("radix", cpp_files=["radix.cpp"])
    except Exception:
        return None


def _portable_fast_compare_key(x: torch.Tensor, y: torch.Tensor) -> int:
    """Same contract as radix.cpp's fast_compare_key: length of the common prefix of
    two 1D CPU int tensors."""
    common_len = min(x.shape[0], y.shape[0])
    if common_len == 0:
        return 0
    neq = x[:common_len] != y[:common_len]
    if not bool(neq.any()):
        return common_len
    return int(neq.to(torch.int64).argmax())


def fast_compare_key(x: torch.Tensor, y: torch.Tensor) -> int:
    # compare 2 1-D int cpu tensors for equality
    module = _load_radix_module()
    if module is None:
        return _portable_fast_compare_key(x, y)
    return module.fast_compare_key(x, y)
