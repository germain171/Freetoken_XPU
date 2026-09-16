from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from .backend import default_device_type
from .utils import KernelConfig, load_jit, make_cpp_args

if TYPE_CHECKING:
    import torch
    from tvm_ffi import Module

DEFAULT_INDEX_KERNEL_CONFIG = KernelConfig(num_threads=128, max_occupancy=1, use_pdl=False)


@functools.cache
def _jit_store_module(
    element_size: int,
    *,
    config: KernelConfig = DEFAULT_INDEX_KERNEL_CONFIG,
) -> Module:
    args = make_cpp_args(element_size, *config)
    return load_jit(
        "store",
        *args,
        cuda_files=["store.cu"],
        cuda_wrappers=[("launch", f"StoreKernel<{args}>::run")],
    )


def _portable_store_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    """Plain-ATen fallback for backends with no JIT-compiled CUDA .cu kernel: index_copy_
    is a native scatter-by-row op on every backend. indices are assumed unique within one
    call (a fresh token never shares its cache slot with another in the same store), the
    same assumption the CUDA kernel's independent per-row writes make."""
    num_tokens = k_cache.shape[0]
    k_cache_flat = k_cache.view(num_tokens, -1)
    v_cache_flat = v_cache.view(num_tokens, -1)
    idx = indices.long()
    n = idx.shape[0]
    k_cache_flat.index_copy_(0, idx, k.reshape(n, -1).to(k_cache_flat.dtype))
    v_cache_flat.index_copy_(0, idx, v.reshape(n, -1).to(v_cache_flat.dtype))


def store_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> None:
    if default_device_type() != "cuda":
        return _portable_store_cache(k_cache, v_cache, indices, k, v)

    num_tokens = k_cache.shape[0]
    k_cache = k_cache.view(num_tokens, -1)
    v_cache = v_cache.view(num_tokens, -1)
    element_size = k_cache.shape[1] * k_cache.element_size()
    module = _jit_store_module(element_size)
    module.launch(k_cache, v_cache, indices, k, v)
