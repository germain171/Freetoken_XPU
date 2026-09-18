"""Exact-size pinned host tensors (e.g. offload expert banks).

The offload gather kernel (``fast_index_copy``) reads host memory zero-copy from the
GPU, so allocations must be pinned + device-mapped. We avoid
``torch.empty(pin_memory=True)`` because its caching allocator rounds sizes up to the
next power of two (a 70GB bank would reserve 128GB).

Intel-XPU note (docs/intel-port/README.md, Milestone 7): the exact-size CUDA path
above needs ``freetoken.kernel._pinned_tensor``, a compiled extension that calls
``cudaHostAlloc``/``cudaHostRegister``/``cudaHostGetDevicePointer`` directly -- CUDA
driver APIs with no Level-Zero/SYCL equivalent wired up anywhere in this codebase, and
no drop-in portable substitute. Genuinely porting the zero-copy device-mapped path is
real, unscoped low-level R&D (a new native extension against Intel's USM-host-memory
APIs, plus confirming Triton-XPU's kernel launch path can even dereference a raw
host-mapped pointer) -- not attempted here. What *is* done here is a correctness-first
fallback for callers that don't need zero-copy, only "pinned enough for a fast H2D/D2H
copy": ``torch.empty(..., pin_memory=True)`` works on XPU today (confirmed against
torch==2.14.0+xpu) and is exactly what CpuMoeExecutor's per-step IO buffers need. It
eats the power-of-two rounding this module's docstring warns about, which matters for
multi-GB bank allocations (host_banks.py) but is negligible for the small
[batch_size, hidden_size]-shaped buffers this fallback actually serves -- those never
take the "cuda" backing in host_banks.HostBank anyway (born-pinned banks are opt-in via
FREETOKEN_BANK_CUDA_ALLOC, off by default), so this fallback's blast radius is limited
to CpuMoeExecutor's own buffers, not the large-bank path."""

from __future__ import annotations

import importlib
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _load_pinned_extension():
    try:
        return importlib.import_module("freetoken.kernel._pinned_tensor")
    except ImportError:
        return None


def _cuda_extension_available() -> bool:
    return torch.cuda.is_available() and _load_pinned_extension() is not None


def _has_pinnable_accelerator() -> bool:
    return torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available())


def _portable_pin(t: torch.Tensor) -> torch.Tensor:
    """Best-effort torch.pin_memory() fallback -- used only when the exact-size CUDA
    extension isn't available. Never raises: an accelerator that refuses to pin a given
    tensor (or none present at all) just means slower ordinary-copy transfers later, not
    a correctness problem, so callers get an unpinned tensor back rather than a crash."""
    if not _has_pinnable_accelerator():
        return t
    try:
        return t.pin_memory()
    except RuntimeError:
        return t


def create_pinned_tensor_like(input: torch.Tensor) -> torch.Tensor:
    """Create a CPU pinned tensor with the same size, stride, and dtype as input."""
    if _cuda_extension_available():
        return _load_pinned_extension().create_pinned_tensor_like(input)
    return _portable_pin(torch.empty_like(input, device="cpu"))


def copy_to_pinned_tensor(input: torch.Tensor) -> torch.Tensor:
    """Copy a CPU tensor into exact-size cudaMallocHost pinned storage."""

    output = create_pinned_tensor_like(input)
    with torch.no_grad():
        output.copy_(input)
    return output


def alloc_pinned_tensor(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    """Allocate an exact-size, uninitialized pinned host tensor via cudaHostAlloc."""
    if _cuda_extension_available():
        return _load_pinned_extension().alloc_pinned_tensor(list(shape), dtype)
    return _portable_pin(torch.empty(*shape, dtype=dtype, device="cpu"))


def host_register(addr: int, nbytes: int) -> None:
    """cudaHostRegister ``nbytes`` at ``addr`` as portable+mapped (pin-after-fill).

    CUDA-only, no portable equivalent (pinning an *existing* buffer in place isn't
    exposed by torch.xpu). Callers already gate this behind torch.cuda.is_available()
    (see host_banks.py's pin_banks()/PinPipeline), so this only ever runs when the
    extension is actually present -- asserted here rather than silently no-op'd, since a
    caller reaching this on a backend that can't honor it is a bug in that gate, not a
    normal degraded-but-correct path."""
    ext = _load_pinned_extension()
    if ext is None:
        raise RuntimeError(
            "host_register() has no portable fallback (see this module's docstring) and "
            "the CUDA _pinned_tensor extension isn't available -- the caller should have "
            "gated this behind torch.cuda.is_available()."
        )
    ext.host_register(addr, nbytes)


@lru_cache(maxsize=1)
def _host_ptr_identity() -> bool:
    # cached per process: FreeToken pins one CUDA device per process (set at engine launch)
    return bool(_load_pinned_extension().host_ptr_identity())


def device_ptr(t: torch.Tensor) -> int:
    """Base address of ``t`` as the GPU must dereference it.

    Equals ``data_ptr()`` on CUDA tensors and wherever pinned host memory is
    device-visible at its host VA (Linux/UVA). On Windows/WDDM registered memory maps
    to a different device address, so zero-copy consumers must use this, not
    ``data_ptr()``. Host tensors must be pinned+mapped.

    Off CUDA (no _pinned_tensor extension at all -- e.g. XPU): there is no separate
    device-mapped VA in play here since the zero-copy gather path this feeds
    (offload_cache.py's fast_index_copy) isn't reachable without the extension either
    (see this module's docstring) -- data_ptr() is returned as-is for any caller that
    still reaches this defensively."""
    ext = _load_pinned_extension()
    if ext is None:
        return t.data_ptr()
    if t.is_cuda or _host_ptr_identity():
        return t.data_ptr()
    return ext.host_device_ptr(t.data_ptr())
