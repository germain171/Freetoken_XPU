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

## Next: Milestone 1

Generalize `kernel/backend.py`'s `device_capability()` — it currently
hardcodes `torch.cuda.is_available()` and returns `(0, 0)` for anything
else, which would treat a real, working XPU device as "no accelerator."
