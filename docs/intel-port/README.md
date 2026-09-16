# Intel backend exploration — working notes

Private fork exploring whether FreeToken's engine can run on Intel GPUs
(Arc B-series and up), starting from the Triton fallback path. See the
main README's fork notice and the upstream project/paper for what this
*isn't* — none of the core engine design here is ours.

## Milestone 0 — DONE: Triton-on-Intel-XPU works on this hardware

Confirmed on an Intel Arc Pro B60, Windows 11, using the `torch==2.14.0+xpu`
/ `triton==3.8.0` combo already installed for a separate project on this
machine — Triton bundles Intel's own `intel-xpu-backend-for-triton` driver
(`triton.backends.intel.driver.XPUDriver`) once PyTorch-XPU is installed;
no separate toolchain install was needed.

**Gotcha**: Triton's Intel driver JIT-compiles a small native helper
(`spirv_utils`, from `driver.c`) the first time it's used per process, and
needs a real C compiler on PATH to do it — nothing Triton-specific, just an
ordinary missing-tool error (`RuntimeError: Failed to find C compiler`) if
skipped. MSVC Build Tools were already installed on this machine but not
active in a plain shell. Fix: load the VS dev environment (`vcvars64.bat`)
in the *same shell session* before running any Triton/XPU code —
`test_vecadd.py` in this folder is the kernel itself; it doesn't load
vcvars on its own, the invoking shell needs to have already sourced it
(in PowerShell: run `cmd /c vcvars64.bat && set`, apply the resulting
vars to the current process's environment, then run the script in that
same session).

Verified: a hand-written `tl.jit` vector-add kernel, compiled and executed
via the Intel XPU driver, matched native PyTorch elementwise-add exactly
(max diff `0.0`) on real hardware.

Now a real, permanent regression check, not just this write-up:
`tests/test_intel_xpu_triton_smoke.py` (skips itself on a non-XPU machine).
If a future torch/triton/driver update ever breaks this again, that test
fails immediately instead of the breakage surfacing as a confusing error
three milestones later.

## Milestone 1 — DONE: single-GPU device binding is no longer CUDA-only

Investigated further than first planned: `kernel/backend.py`'s
`device_capability()` turned out *not* to need changing — its only real
callers (`layers/quantization/linear/fp8_tensor.py`,
`layers/quantization/moe/nvfp4.py`) gate CUDA-*generation*-specific
features (native FP8 tensor cores, NVFP4's Ampere-through-Hopper range),
which are genuinely inapplicable on Intel hardware. Returning `(0, 0)` for
XPU there is correct, not a bug.

The actual root was `gpu_select.py`'s `bind_assigned_gpu()`, called from
`engine/engine.py:309` as one of the first things the engine does — it
unconditionally used `torch.device("cuda", ...)` and `torch.cuda.*`.
Scoped to the single-GPU case only (no `--gpu` flag): the multi-GPU /
NVML-UUID resolution path (`resolve_gpu_uuids`, `_visible_of_physical`)
stays CUDA-only on purpose, since NVML has no XPU equivalent — that's a
separate, later piece of work, not silently broken.

Added `kernel/backend.py::default_device_type()` — an ordered, extensible
probe list (`cuda` then `xpu`; AMD ROCm needs no entry of its own, since a
ROCm build of torch already reports through `torch.cuda`). `bind_assigned_gpu()`'s
no-`--gpu`-published path now resolves through this instead of hardcoding
`"cuda"`. Tests: `tests/kernels/test_backend.py`,
`tests/test_gpu_select.py`.

## Next: Milestone 2

Port the format-agnostic Triton kernels (`activation.py`, `norm.py`,
`rope.py`, `sampling.py`, `causal_conv1d_triton.py`, `attention.py`,
`moe_router.py`, `moe_align.py`, `fused_moe.py` in BF16/FP16 mode) — none
of these depend on an NVIDIA-only number format. Explicitly deferred,
likely permanently: `nvfp4_*.py` / `mxfp4_moe.py` implement NVIDIA-specific
4-bit float formats tied to Blackwell hardware features the Arc B60
(Battlemage/Xe2) doesn't have.
