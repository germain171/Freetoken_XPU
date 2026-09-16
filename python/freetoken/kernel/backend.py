"""Availability probes for the optional native kernel packages.

When flashinfer / sgl_kernel are installed the call-sites use their fused CUDA
ops; otherwise they fall back to the pure-Triton kernels in
``freetoken.kernel.triton``. ``find_spec`` only checks that the package is
importable (no import side effects), and the result is cached.
"""
from __future__ import annotations

import functools
import importlib.util

import torch


def _importable(name: str) -> bool:
    # find_spec normally returns None when a package is absent, but it can raise
    # (broken parent package, or a meta_path finder that blocks the name); treat
    # any failure as "not available" so callers cleanly fall back to triton.
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


@functools.cache
def is_flashinfer_installed() -> bool:
    return _importable("flashinfer")


@functools.cache
def is_sgl_kernel_installed() -> bool:
    return _importable("sgl_kernel")


@functools.cache
def is_vllm_installed() -> bool:
    return _importable("vllm")


# Checked in this order; first one whose probe returns True wins. An AMD ROCm
# build of torch reports through torch.cuda too (HIP mirrors the CUDA API), so
# it needs no entry of its own here.
_DEVICE_TYPE_PROBES: "tuple[tuple[str, object], ...]" = (
    ("cuda", lambda: torch.cuda.is_available()),
    ("xpu", lambda: hasattr(torch, "xpu") and torch.xpu.is_available()),
)


@functools.cache
def default_device_type() -> str | None:
    """First available accelerator's torch device-type string ("cuda", "xpu", ...),
    or None on a CPU-only machine. Add a vendor by appending its (name, probe) pair
    to _DEVICE_TYPE_PROBES above -- callers that branch on this string, rather than
    hardcoding "cuda", don't need to change."""
    for device_type, probe in _DEVICE_TYPE_PROBES:
        try:
            if probe():
                return device_type
        except Exception:
            continue
    return None


def device_module(device: "torch.device | str"):
    """The torch.<device_type> namespace (torch.cuda, torch.xpu, ...) for stream/event/
    memory calls that have no device-generic entry point (unlike e.g. torch.empty(device=...)).
    Confirmed API-compatible for torch.xpu: Stream, Event (incl. enable_timing/elapsed_time),
    stream(), set_stream(), current_stream(), synchronize(), mem_get_info(), empty_cache(),
    reset_peak_memory_stats() all mirror torch.cuda's signatures on torch==2.14.0+xpu."""
    device_type = device.type if isinstance(device, torch.device) else torch.device(device).type
    return getattr(torch, device_type)


def pdl_launch_kwargs(enabled: bool) -> dict:
    """Extra kwargs for a Triton kernel[grid](...) call that enables PDL at the
    launch level (as opposed to a kernel-body tl.constexpr of the same name,
    which is a normal argument and doesn't need this).

    ``launch_pdl`` is a CUDA-only special-cased Triton launcher option, not a
    universal one -- confirmed live: Intel's XPU backend raises
    "Keyword argument launch_pdl was specified but unrecognised" if it's
    passed at all, even as False. So it must be omitted entirely off CUDA,
    not just set to a falsy value."""
    return {"launch_pdl": enabled} if torch.cuda.is_available() else {}


@functools.cache
def device_capability() -> tuple[int, int]:
    """Compute capability of the current device as (major, minor); (0, 0) without CUDA."""
    if not torch.cuda.is_available():
        return (0, 0)
    major, minor = torch.cuda.get_device_capability()
    return (int(major), int(minor))


@functools.cache
def driver_cuda_version() -> int | None:
    """Max CUDA version the installed NVIDIA driver supports (``13000`` == CUDA 13.0),
    or None if undetermined. Driver-JIT kernels (PTX compiled at runtime, e.g.
    flashinfer's CuTe-DSL paths) are gated by this, not by any package's build-time
    toolkit version. Resolved through the ``_pinned_tensor`` extension's link-time
    cudart, so it works wherever the extension builds (including Windows) -- no dlopen
    by soname."""
    try:
        from freetoken.kernel.pinned import _load_pinned_extension

        version = int(_load_pinned_extension().driver_cuda_version())
    except Exception:
        return None
    return version or None  # 0 == no driver installed
