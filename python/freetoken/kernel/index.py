from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Tuple

import torch

from .backend import default_device_type
from .utils import KernelConfig, load_jit, make_cpp_args

if TYPE_CHECKING:
    import torch
    from tvm_ffi import Module

DEFAULT_INDEX_KERNEL_CONFIG = KernelConfig(num_threads=128, max_occupancy=1, use_pdl=False)


@functools.cache
def _jit_index_module(
    element_size: int,
    *,
    num_splits: int = 1,
    config: KernelConfig = DEFAULT_INDEX_KERNEL_CONFIG,
) -> Module:
    args = make_cpp_args(element_size, num_splits, *config)
    return load_jit(
        "index",
        *args,
        cuda_files=["index.cu"],
        cuda_wrappers=[("launch", f"IndexKernel<{args}>::run")],
    )


def num_splits_for(element_size: int) -> int:
    """Split factor for a row of ``element_size`` bytes; also used by the AOT
    shape table (kernel/aot_models.py), which must reproduce it exactly."""
    if element_size % 2048 == 0:
        return 4
    if element_size % 1024 == 0:
        return 2
    return 1


def _portable_indexing(
    weights: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor | None,
    vocab_range: Tuple[int, int] | None,
) -> torch.Tensor:
    """Plain-ATen fallback for backends with no JIT-compiled CUDA .cu kernel (index_select
    is already a native, efficient gather on every backend -- no hand-written kernel needed
    here, unlike the Triton files this port otherwise required). Mirrors the CUDA kernel's
    vocab_range contract: rows whose global index falls outside [start, start + length) come
    back as zero, so the TP all_reduce in VocabParallelEmbedding.forward sums correctly."""
    idx = indices.long()
    if vocab_range is None:
        gathered = weights.index_select(0, idx)
    else:
        start, length = vocab_range
        local = idx - start
        mask = (local >= 0) & (local < length)
        gathered = weights.index_select(0, local.clamp(0, length - 1))
        gathered = torch.where(mask.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    if output is None:
        return gathered
    output.copy_(gathered)
    return output


def indexing(
    weights: torch.Tensor,
    indices: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    vocab_range: Tuple[int, int] | None = None,  # (start, length)
) -> torch.Tensor:
    if default_device_type() != "cuda":
        return _portable_indexing(weights, indices, output, vocab_range)

    if output is None:
        output = weights.new_empty(indices.shape[0], weights.shape[1])

    element_size = weights.shape[1] * weights.element_size()
    module = _jit_index_module(element_size, num_splits=num_splits_for(element_size))
    module.launch(weights, indices, output, vocab_range)
    return output
