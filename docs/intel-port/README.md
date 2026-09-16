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

## Milestone 2 — in progress: porting the format-agnostic Triton kernels

Target list (none depend on an NVIDIA-only number format): `activation.py`,
`norm.py`, `rope.py`, `sampling.py`, `causal_conv1d_triton.py`,
`attention.py`, `moe_router.py`, `moe_align.py`, `fused_moe.py`. Explicitly
deferred, likely permanently: `nvfp4_*.py` / `mxfp4_moe.py` implement
NVIDIA-specific 4-bit float formats tied to Blackwell hardware features the
Arc B60 (Battlemage/Xe2) doesn't have.

### `norm.py` — DONE

`rmsnorm` / `fused_add_rmsnorm` / `gemma_rmsnorm` all verified correct on
real XPU hardware against a plain-PyTorch reference (`tests/kernels/test_norm_xpu.py`).
The math itself (`tl.math.rsqrt`, `tl.sum`, `tl.load`/`tl.store`) had nothing
NVIDIA-specific in it, and its one CUDA import
(`triton.language.extra.cuda`'s PDL helpers) is inert on XPU because
`is_sm90_supported()` already degrades to `False` cleanly rather than
raising (confirmed: it goes through `torch.cuda.is_available()`, doesn't
assume CUDA is present).

**Real bug found and fixed, not just a portability gap**: `launch_pdl=pdl`
was being passed straight to the Triton kernel launch unconditionally.
That's a CUDA-only special-cased launcher option, distinct from an
ordinary same-named `tl.constexpr` kernel parameter (which `hc.py`,
`moe_router.py`, and `moe_shared_gate.py` also use, harmlessly — Triton
binds those as normal arguments since they're declared in the kernel
signature). Intel's backend rejects the unrecognized special kwarg outright,
even when its value is `False`:
```
KeyError: 'Keyword argument launch_pdl was specified but unrecognised'
```
Fixed with a small shared helper, `kernel/backend.py::pdl_launch_kwargs()`,
that only includes the kwarg on CUDA. `activation.py` has the identical
bug in the same shape (`launch_pdl=pdl` passed the same unconditional way)
but isn't fixed yet — no point fixing it in isolation while the file still
can't run on XPU at all (see below), since there'd be no test to prove it.

### `activation.py` — blocked, needs more than a portability fix

`_fast_tanh`/`_fast_ex2` use `tl.inline_asm_elementwise` with raw NVIDIA
PTX assembly (`tanh.approx.f32`, `ex2.approx.f32`) — real GPU machine code,
not portable Triton. Every activation variant except plain GELU (erf) runs
through one of these. Porting this file means reimplementing those two
fast-math paths with portable Triton ops (or Intel-specific fast
approximations, if any turn out to exist) — real numerics work, not a
search-and-replace. Picking this up after clearing the rest of the target
list.

### `rope.py` — DONE

The clean case, for once: no PDL scaffolding, no raw PTX, no libdevice —
just `tl.load`/`tl.store` and plain arithmetic in both the single-axis and
3-axis (mrope) kernels. The only blocker was `assert query.is_cuda and
key.is_cuda and positions.is_cuda` in both public functions, with nothing
CUDA-specific behind it. Relaxed to `not (x.is_cpu ...)` -- confirmed
tensors expose `.is_xpu` too, but the CPU-exclusion form needs no update
if a third accelerator type shows up later.

Verified on real XPU hardware: both `is_neox` layouts (split-half vs
interleaved-pairs) against a hand-written reference, and the mrope kernel
cross-checked against this same file's own `apply_mrope_torch_fallback`
rather than a second hand-written reference. All passed on the first
attempt -- no new kernel bug this time, just the guard. Tests:
`tests/kernels/test_rope_xpu.py`.

### Next up

`sampling.py` or `causal_conv1d_triton.py` — same process: check for raw
PTX / CUDA-only imports first, don't assume "format-agnostic" means
"portable" (`activation.py` and the `launch_pdl` bug both looked fine
until actually checked).
