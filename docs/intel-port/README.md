# Intel backend exploration — working notes

Private fork ([Freetoken_XPU](https://github.com/germain171/Freetoken_XPU)) exploring whether
FreeToken's engine can run on Intel GPUs (Arc B-series and up), starting from the Triton
fallback path. See the main README's fork notice and the upstream project/paper for what
this *isn't* — none of the core engine design here is ours.

**Attribution**: the work documented in this file (device-generic fixes, the Triton/Intel
kernel bug investigations and fixes, the test suites, and this write-up itself) was
produced by [Claude Code](https://claude.com/claude-code) running Claude Sonnet 5,
directed and reviewed by the repo owner at every step, with every claim in this document
verified by actually running the tests on real Intel Arc B60 hardware rather than taken
on faith. Nothing here should be read as a claim of authorship over the upstream
FreeToken project (see the main README's Citation/Acknowledgment sections).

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

### `activation.py` — DONE: the one file that needed real numerics work

`_fast_tanh`/`_fast_ex2` used `tl.inline_asm_elementwise` with raw NVIDIA
PTX assembly (`tanh.approx.f32`, `ex2.approx.f32`) — real GPU machine
code, not portable Triton. Every activation variant except plain GELU
(erf) ran through one of these, so this genuinely needed reimplementing
the fast-math paths, not a search-and-replace.

Checked for a portable "fast" equivalent before falling back to exact
math: `triton.language.extra.libdevice` lists `fast_tanhf`/`fast_expf` in
its interface, but calling either raises `AttributeError: module
'triton.language.extra.intel.libdevice' has no attribute 'fast_tanhf'` --
not implemented on Intel's backend. Confirmed instead, individually, on
real hardware: `libdevice.tanh` (exact, not the hardware approximation)
and `tl.exp2` (a portable **core**-Triton primitive, not a
libdevice/CUDA-specific call -- already used elsewhere in this codebase,
e.g. `causal_conv1d_triton.py`) both work correctly.

Both helpers now take a `USE_FAST_PTX: tl.constexpr`, resolved once in
Python via `kernel.backend.default_device_type() == "cuda"` -- CUDA keeps
the original raw-PTX path unchanged (no performance regression on the
platform this was tuned for), everywhere else uses the confirmed-portable
fallback (marginally slower than the hardware approximation, correctness-
neutral). Also picked up the same `launch_pdl` bug as `norm.py` (fixed
with the same `pdl_launch_kwargs()` helper) and the `is_cuda` ->
`is_cpu`/`is_contiguous` guard split.

Verified on real XPU hardware against PyTorch references for all five
variants: SILU, GELU (erf), GELU_TANH, SWIGLUOAI, and SWIGLU_CLAMP (the
latter two with a deliberately wide input range so the gate/up clamping
actually triggers, not just the unclamped middle of the range), plus the
`out=` in-place-write code path specifically (a separate branch from the
allocate-fresh path, worth its own check). Tests:
`tests/kernels/test_activation_xpu.py`.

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

### `causal_conv1d_triton.py` — DONE, zero source changes

The cleanest file yet: no PDL, no cooperative-grid launch, no raw PTX (its
`tl.exp2` call is a portable Triton builtin the compiler lowers per-backend
-- the file's own comment about it hitting CUDA's native `ex2.approx` SFU
op describes what CUDA's backend does with it, not something the code
requires), no CUDA-only imports, no `is_cuda` asserts anywhere. Verified
on real XPU hardware against hand-written references: varlen/prefill with
cold (zero) left-context, varlen continuing from a real non-zero
`conv_states` initial state (the trickier read/write path), and single-token
decode including the conv_state shift-and-append. All three passed
unmodified on the first attempt. Tests: `tests/kernels/test_causal_conv1d_xpu.py`.

### `sampling.py` — not started, flagged as substantially harder

Read through it before starting and it's a different tier of risk than
anything ported so far, worth deciding on deliberately rather than
discovering mid-port:

- `torch.cuda.get_device_properties(device).multi_processor_count` in
  `_num_sm()` -- CUDA-specific property; unclear what (if anything) is the
  right XPU equivalent field.
- `torch.cuda.is_current_stream_capturing()` in `_gen_u()` -- CUDA-graph
  capture check, no obvious XPU analog.
- A `.cg` PTX cache-modifier hint passed to `tl.load` (`cache_modifier=".cg"`)
  -- unclear whether Intel's backend understands or just ignores it.
- **`launch_cooperative_grid=G > 1`** -- same *category* of bug as
  `launch_pdl` (a special-cased CUDA launcher kwarg), but higher stakes:
  this one gates genuine cross-CTA synchronization (`_row_barrier`'s atomic
  spin-wait, used by the fused top-k/top-p kernels). Getting the kwarg
  accepted wouldn't be enough on its own -- true cooperative-launch
  guarantees (all CTAs of a grid genuinely co-resident and schedulable
  together) are a real hardware/driver capability question, not just a
  naming mismatch. If Intel's backend can't actually guarantee that, the
  spin-barrier can deadlock instead of just running slow or erroring
  cleanly -- a correctness/hang risk, not merely a portability gap.

**Update: investigated properly, and it's in much better shape than the
initial read suggested.** Tested the actual hazard first, in a subprocess
with a hard 20s timeout so a wrong guess would time out rather than hang
this session: a minimal kernel using `launch_cooperative_grid=True` with
the exact `_row_barrier` atomic-spin-wait pattern across 4 CTAs.
**Completed cleanly, correct result, no deadlock** -- the kwarg is
accepted (unlike `launch_pdl`) and genuine cross-CTA co-residency holds.
This was the one risk in this file that could have meant "not portable at
all, needs a redesign"; it doesn't.

The other three flagged concerns all turned out fixable or non-issues,
checked one at a time before writing any kernel-adjacent code:

- `_num_sm()` called `torch.cuda.get_device_properties().multi_processor_count`
  unconditionally. Intel's own architecture docs are explicit: "for
  subslice read SM, and for EU read CUDA core" -- `gpu_subslice_count`
  (20 on this card) is the right analog, not `max_compute_units` (160,
  which is EU/CUDA-core count, a finer granularity). This value only
  drives grid-sizing heuristics, not correctness, so getting it slightly
  wrong would cost performance, not wrong answers -- lower stakes than it
  looked.
- `torch.cuda.is_current_stream_capturing()` in `_gen_u`: `torch.xpu`
  mirrors this exact API under the same name. Not a portability gap at
  all -- just needed dispatching to the tensor's own `device.type`
  instead of hardcoding `torch.cuda`.
- The `.cg` cache-modifier hint on `tl.load`: accepted without error,
  correct results. Doesn't matter whether Intel's backend honors it or
  silently ignores it.

Fixed all three (`kernel/triton/sampling.py`), then verified `softmax()`
end to end on real hardware -- plain single-row-per-CTA case, the
multi-CTA online-softmax merge path (forced via wide vocabularies, since
`_MIN_CHUNK` only splits above 4096 columns), per-row temperature tensors,
and the empty-batch edge case. All passed. Tests:
`tests/kernels/test_sampling_xpu.py`.

**Not yet covered — real remaining scope, not an oversight**: the fused
top-k/top-p kernels (`_topk_fused`, `_topp_fused`, `_bits_round`,
`_pmass_round`, `_keep_tail`) are untested. These are exactly the
functions that actually exercise the cooperative launch this section
spent most of its effort de-risking, so don't assume the cooperative-
launch result generalizes to them without testing. They also use
`tl.histogram()` extensively feeding into atomic operations
(`_bits_round`'s `tl.atomic_add(hist_ptr + jj, acc)`, `_pmass_round`'s
scatter-add into `priv_ptr`) -- worth specifically re-checking each one
against the `moe_align.py` histogram-derived-mask bug pattern before
trusting them, not assuming this file is now generally safe just because
`softmax()` and the cooperative-launch primitive both checked out.

### `moe_align_block_size.py` — blocked, and this one's more serious than it looked

Looked like the cleanest candidate yet on inspection: no PDL, no
cooperative launch, no raw PTX, no `is_cuda` assert anywhere, and its one
`tl.debug_barrier()` is intra-CTA only (`_moe_align_small` launches with
grid `(1,)` -- ordinary single-workgroup sync, nothing like `sampling.py`'s
cross-CTA spin barrier). Wrote three real tests
(`tests/kernels/test_moe_align_xpu.py`, covering both the small single-CTA
path and the large four-kernel-pipeline path) expecting them to pass
outright the way `causal_conv1d_triton.py` had.

**All three failed, and not with a clean error — with silently wrong
output**, which is a more concerning class of finding than anything else
in this port so far:
- Small path: `expert_ids` came back with the wrong per-block expert
  assignment (`[0,0,0,0,0,0,...]` instead of the expected
  `[0,0,1,1,2,2,...]`).
- Large path: `num_tokens_post_pad` came back as exactly `0` -- the
  four-kernel pipeline produced no output at all.

Isolated the large-path failure to `_fill_and_count`, the *simplest*
kernel in the whole file (no dynamic loops, no cooperative anything --
just masked loads, `tl.histogram`, and a masked vector `tl.atomic_add`):
calling it alone leaves `counts` completely empty (sum `0`, expected
`5000`). Three follow-up isolation probes, saved in
`moe_align_investigation/` alongside this file so the work doesn't need
redoing:

1. `tl.histogram()` alone on a small vector -- **correct**.
2. A masked *vector* `tl.atomic_add` (not scalar) on a single CTA --
   **correct**.
3. ~20 CTAs concurrently `atomic_add`-ing into one shared buffer (the
   exact multi-CTA-accumulation pattern `_fill_and_count` relies on) --
   **correct**, exact expected sum.

So every individual primitive `_fill_and_count` uses checks out fine in
isolation, yet the real kernel -- which combines all three in one launch
across ~20 CTAs -- produces nothing. Bisected `_fill_and_count` itself
piece-by-piece from there (probes 4-6 in `moe_align_investigation/`) rather
than testing primitives separately, and found the exact root cause:

**`tl.atomic_add(ptr, h, mask=h > 0)`, where `h = tl.histogram(...)`, silently
zeros the entire result** -- specifically when the mask is built *from the
histogram's own output*. An unmasked `tl.atomic_add(ptr, h)` of the same `h`
works fine; masking with an unrelated self-referential value (`h = le + 1;
mask = h > 0`) also works fine. It's specific to a histogram-derived
predicate feeding an atomic op. `(h > 0)` is a pure zero-add-skip
optimization (adding 0 is a correctness-neutral no-op) -- **fixed** by
gating that clause to CUDA only via a new `SKIP_ZERO_BINS: tl.constexpr`,
resolved once in Python via `kernel.backend.default_device_type() ==
"cuda"`, not computed inside the kernel (a `@triton.jit` body can't call
arbitrary Python device-detection code). `moe_align_block_size`'s large
path (`_fill_and_count` -> `_cumsum_experts` -> `_fill_expert_ids` ->
`_scatter`) is now verified correct on real hardware.

Checked upstream before settling on this: the closest known issue is
[triton-lang/triton#7402](https://github.com/triton-lang/triton/issues/7402)
("`tl.atomic_add` is not correct across threads"), fixed in Triton 3.5.0 --
a maintainer's diagnosis that a masked atomic's result gets broadcast to
lanes that never participated, producing undefined values. Similar *shape*
of bug (partial-participation atomics + broadcast/masking gone wrong), but
their repro was about the atomic's *return value*; ours is about a mask
built from a prior op's *result*. We're on Triton 3.8.0 (after that fix)
and still hit this, which points at Intel's separate out-of-tree backend
(SPIR-V, not PTX) either not inheriting that fix or having a sibling bug
in the same area. Worth filing upstream against
[intel/intel-xpu-backend-for-triton](https://github.com/intel/intel-xpu-backend-for-triton)
with `probe_4_histogram_result_as_atomic_mask.py` as the repro.

**`_moe_align_small` (the small/single-CTA path) was also broken, separately
-- now fixed.** Wrong per-block `expert_ids` assignment: the buffer came back
reading as all zeros except the first two slots, which turned out to be
uninitialized `torch.empty` memory that happened to already be zero, not
evidence of any successful write -- confirmed by re-running with the output
buffer pre-filled with `-1` instead of using `torch.empty`, which showed nothing
gets written at all except by pure chance.

Bisected with fresh isolation probes (`probe_5`/`probe_6` in
`moe_align_investigation/`) after the original four (histogram itself, the
mask-derived-atomic_add bug above, the histogram->cumsum chain, and the
dynamic `tl.range(0, tl.max(nblk, 0))` loop alone) all checked out correct
in isolation. The precise finding: `cnt`/`nblk`/`excl_blk`/even
`tl.max(nblk, 0)` all read back exactly correct when stored and inspected
directly (`probe_5`) -- but using register-resident `nblk` (a value that
traces back through `tl.histogram()`) as *both* a dynamic `tl.range` trip
count and a per-lane store mask in the same loop silently drops nearly
every store. Bisecting further (`probe_6`) isolated it to `nblk`
specifically, not `excl_blk` (round-tripping `excl_blk` alone through
scratch memory changes nothing; round-tripping `nblk` alone fully fixes
it). Fix: store `nblk` to a small scratch buffer, `tl.debug_barrier()`,
reload it, and use the *reloaded* value for the loop bound and mask --
gated by `ROUNDTRIP_NBLK: tl.constexpr` (`default_device_type() != "cuda"`),
so CUDA's path is byte-for-byte unchanged. A third distinct flavor of the
same underlying family as the large-path bug above: a value that traces
back through `tl.histogram()` behaving correctly on its own but incorrectly
once fed into certain later per-lane control-flow/masking, on Intel's
backend specifically. Verified on real hardware against the original
uniform-load shape and a new skewed-load shape (some experts empty, unlike
the original repro where every expert had `nblk=2`). Tests:
`tests/kernels/test_moe_align_xpu.py` (all four tests pass now, no more
`xfail`).

**Why this matters more than `sampling.py`'s or `activation.py`'s
blockers**: those are both "haven't tried yet, expect it to be hard"
risk flags. This was a "looked clean, got tested, produced silently wrong
answers on hardware" result -- for something running deep inside expert
routing, a silent wrong answer is a correctness landmine, not a crash you'd
notice immediately. Don't assume any other seemingly-clean file is safe
without the same real-hardware verification this whole effort has been
built around from Milestone 0 onward. It paid off directly here: real
testing found a real, fixable, upstream-reportable Triton bug, not just a
FreeToken portability gap.

### `attention.py` — partially done: `paged_attention` verified, two siblings still untested

Fixed for real, not just relaxed: all four `.is_cuda` asserts (same `not
x.is_cpu` treatment as `rope.py`), plus `_optin_smem_bytes()`, which called
`torch.cuda.get_device_properties()` unconditionally to size shared-memory
tiles. That one needed no new fallback logic -- `_select_extend_tile()`
already treats a `0` "unknown" budget as "pick the conservative small
tiles," so `_optin_smem_bytes` just needed to return `0` instead of
crashing when `torch.cuda.is_available()` is `False`.

Deliberately tested `paged_attention` specifically, not just because it's
the smallest of the file's three entry points: `_paged_attention_kernel`
uses `for start in range(0, kv_len, BLOCK_N)`, where `kv_len` is a
genuinely runtime, data-dependent value loaded from `indptr` -- the same
*category* of data-dependent-trip-count loop as `moe_align.py`'s
still-unresolved bug (there via `tl.range`, here via plain `range()`
inside `@triton.jit`). Given that history, "looks fine" wasn't going to be
good enough on its own here.

**Result: all three variants (plain causal, sliding window, and attention
sinks) matched a hand-written reference exactly on real hardware.** Useful
negative evidence alongside the `moe_align.py` finding: whatever broke
`_fill_and_count` is not a blanket "dynamic-trip-count loops are broken on
this backend" problem -- it's something more specific to that kernel's
exact construction, not a general hazard to assume into every other file
that happens to loop a runtime number of times. Tests:
`tests/kernels/test_paged_attention_xpu.py`.

**Update: both now verified too.**

`decode_paged_attention` (split-K decode) — tested single-split, multi-split
(the whole point of this kernel: exercises the stage1/stage2 online-softmax
merge, not a pass-through), sliding window, and sinks. All four matched
the reference, including `tl.dot` (DPAS on Intel, per
intel-xpu-backend-for-triton's own docs) for the QK^T/PV matmuls. Tests:
`tests/kernels/test_decode_paged_attention_xpu.py`.

`extend_paged_attention` (block-tiled prefill/extend) — tested nonzero-prefix
continuation (the realistic case: `q_abs_pos = prefix_len + local_offset`),
cold-start prefill (`prefix_len == 0`), sliding window, and sinks. All four
matched the reference. This path is also what actually exercises
`_select_extend_tile`/`_optin_smem_bytes` (the shared-memory-budget fix
above) for real. Tests: `tests/kernels/test_extend_paged_attention_xpu.py`.

**Update: both narrower features now verified too, on real hardware --
`attention.py` is entirely done.**

`k_extend`/`v_extend` split kernel (`_extend_attention_split_kernel`, used
when the new tokens' K/V haven't been written into the paged cache yet --
a genuinely different code shape: two separate attention loops, one over
the cached prefix via `kv_indices`, one over the new tokens read directly
from `k_extend`/`v_extend` by absolute token position). Tested by deriving
both calling conventions from the *same* underlying random data (the
primary path's "already cached" inputs, sliced at `prefix_len`), so the two
kernels' outputs are checked against the identical reference rather than
two independently-built ones. Covers the realistic nonzero-prefix case,
`prefix_len == 0` (the first loop runs zero iterations -- worth checking
that degrades cleanly, not just assuming it), and sliding window. All
matched exactly.

`block_ends` (multimodal-span forward-attention: a token inside a vision/
video span also attends forward to the rest of the span, not just
causally-prior keys) on both the primary kernel and, combined, the split
kernel -- the split kernel's `HAS_BLOCKS` branch additionally subtracts
`prefix_len` to convert `block_ends`' absolute coordinate into the second
loop's local one, the one line that's genuinely specific to that kernel's
handling rather than shared with the primary kernel's. Both matched a
reference extended to include the same forward-look-within-a-span rule.
Zero source changes needed beyond the `is_cuda` -> `is_cpu` guard fix
already applied. Tests: `tests/kernels/test_extend_paged_attention_xpu.py`
(9 tests total now, up from 4).

### `moe_router.py` — DONE, zero source changes

Clean on inspection: softmax via portable `tl.exp`, iterative top-k via
`tl.max`/`tl.min`/`tl.where`, `tl.static_range(K)` (compile-time bound,
`K` is `topk`, a real `tl.constexpr`). No raw PTX, no atomics, no
`tl.histogram`, no cooperative launch. No `is_cuda`/`is_cpu` assert
anywhere in the file either -- not a gap, just no explicit guard.

`launch_pdl` here is (like `hc.py`/`moe_shared_gate.py`, unlike
`norm.py`/`activation.py`) a genuine declared `tl.constexpr` kernel
parameter gating `tl.extra.cuda.gdc_wait()`/`gdc_launch_dependents()` --
referenced via an attribute path rather than a top-level import this
time, and never actually `True` on XPU (`is_sm90_supported()` correctly
returns `False` off CUDA). Worth confirming rather than assuming safe by
analogy to `norm.py`'s different reference style -- it is: Triton's
constexpr dead-code elimination means the untaken branch is never touched.

Verified on real hardware: multiple top-k sizes, renormalize on/off, a
genuine token-limit mask, and -- deliberately, not just random data where
ties are vanishingly unlikely -- rows with real tied logits, to exercise
the "lowest expert id wins" rule specifically. All matched a reference
that resolves ties the same way (not just trusting `torch.topk`'s
unspecified tie-breaking to agree). Tests:
`tests/kernels/test_moe_router_xpu.py`.

### `fused_moe.py` — DONE, zero source changes

The cleanest file in the entire target list: the *only* hit for every
known red flag checked across this whole port (PDL, `launch_pdl`,
cooperative launch, raw PTX, `tl.histogram`, `cache_modifier`, CUDA-only
`torch.*` calls) was a single `tl.dot` call, already confirmed correct
via DPAS in `test_decode_paged_attention_xpu.py`. No `is_cuda` assert
anywhere in the call path exercised here (`kernel/moe_impl.py`'s Python
wrappers around this file's kernels).

Notable: `moe_align_block_size_triton` (`kernel/moe_impl.py`, backed by
this file's five `moe_align_block_size_*_kernel`s) is a **completely
different algorithm** from `kernel/triton/moe_align.py`'s
`moe_align_block_size` -- the one with the real, upstream-reportable
`tl.histogram`+`atomic_add` bug. This one is atomics-free by construction:
each grid program owns a private row of a per-pid-per-expert counts
table, so there's no shared-write race to begin with, with a serial
prefix-sum stage instead of a histogram. Tested it in its own right rather
than assuming either "this project's other MoE-align kernel is broken, so
this one probably is too" or "this one is clean on inspection, so it's
probably fine" -- both would have been guessing.

Verified on real hardware: the atomics-free `moe_align_block_size_triton`
against the same reference-checking approach as `moe_align.py`'s tests,
`moe_sum_reduce_triton` (the final top-k-axis reduction) against a plain
`.sum(dim=1)`, and `fused_moe_kernel_triton` (the actual per-expert GEMM)
end-to-end with real `moe_align_block_size_triton` output feeding it --
top-1 (the simple case) and top-2 with routed-weight scaling (exercising
the `// top_k` token-index mapping and the weight multiplication both),
mirroring `moe/fused.py`'s `fused_experts_impl` cache shape/stride
convention exactly rather than a simplified stand-in. Tests:
`tests/kernels/test_fused_moe_xpu.py`.

### `sampling.py` — DONE, zero source changes to `_topk_fused`/`_topp_fused`

The real risk surface, not just `softmax()`: `_topk_fused`/`_topp_fused` are
cooperative-grid, multi-CTA kernels doing a per-row spin barrier
(`_row_barrier`, `tl.atomic_add` as both counter and load), four rounds of
bit-bracketing via `tl.histogram` scattered into a shared per-row histogram
with `tl.atomic_add` (`_bits_round`), and a `cache_modifier=".cg"` load on
the reduction (`tl.load(hist_ptr + jj, cache_modifier=".cg")`). Three
things were worth checking directly rather than assuming safe by analogy:

1. `launch_cooperative_grid=True` on *this* kernel shape specifically.
   Milestone 0 proved cooperative launch doesn't deadlock in general, on a
   toy vector-add kernel -- not that an ~80-register, four-barrier kernel
   like this one schedules co-resident CTAs correctly. It does: both G == 1
   (single CTA, no barrier at all) and G > 1 (genuine multi-CTA cooperative
   launch, forced via a large enough vocab size against this GPU's subslice
   count) were tested explicitly, not just the easy G == 1 case.
2. `cache_modifier=".cg"` on `tl.load`. Confirmed via Intel's own repo
   (`intel/intel-xpu-backend-for-triton#6715`, `#7948`) that `.cg` is a
   supported, even bandwidth-beneficial, cache hint on Intel hardware --
   but that issue talks about PVC (Max 1100), a different SKU than the Arc
   B60 this repo targets, so the real run mattered, not just the tracker.
3. `tl.histogram`-adjacent code in the same file family where
   `moe_align.py` had a real, silent-wrong-output bug (a histogram-derived
   mask on `tl.atomic_add` zeroed the result). `_bits_round`'s
   `tl.atomic_add(hist_ptr + jj, acc)` takes no `mask` argument at all --
   structurally different from the known-bad pattern -- but "structurally
   different" is a reason to test, not a substitute for it.

All three came back clean. Verified on real hardware, across both G == 1
and G > 1 grid shapes: `top_k_renorm_probs`/`top_p_renorm_probs` (exact
match against a from-scratch reference, including the renormalize-back-to-1
check, not just a masked comparison), `top_k_sampling_from_probs`/
`top_p_sampling_from_probs`/`top_k_top_p_sampling_from_probs` (the
inverse-CDF draw is randomized by design, so these check the structural
guarantee -- the drawn token's probability clears the exact kept-set
threshold -- and determinism under a fixed seed, per this file's own
documented contract, rather than an exact-index match), and the
`force_single=True` fallback path directly (the cooperative-launch-failed
retry in `_exact_launch`, exercised on purpose since triggering the real
`RuntimeError` isn't reproducible on demand). Tests:
`tests/kernels/test_sampling_xpu.py`.

## Milestone 2 target list: complete, no remaining gaps

All nine originally-listed kernel files have real, hardware-verified
answers now, every one of them fully ported/confirmed/fixed: `norm.py`,
`rope.py`, `causal_conv1d_triton.py`, `attention.py` (primary paths *and*
the `k_extend`/`v_extend` split kernel *and* `block_ends`, on both
kernels), `moe_router.py`, `fused_moe.py`, `activation.py` (the one file
needing a genuine numerics rewrite, not just a guard/kwarg fix),
`sampling.py` (cooperative multi-CTA fused kernels), and `moe_align.py`
(both paths fixed, after finding two real, distinct Triton/Intel bugs --
see the two write-ups above for the large-path masked-atomic bug and the
small-path `nblk`-round-trip bug). Nothing left open from the original
nine-file target list.

## Milestone 3 — DONE: first real end-to-end generation on Intel XPU

Everything up to here was kernel-level: real hardware, but each Triton file
tested in isolation, never through the actual engine. This milestone is the
first real prefill + decode through `freetoken.llm.LLM` (the same code path
`ft serve` uses) on the Arc B60 -- a tiny (2-layer, hidden_size=256,
head_dim=64) Llama config with random weights, `cuda_graph_max_bs=0` (CUDA
graph capture is genuinely out of scope -- it self-disables cleanly at this
setting; see below). Kernel path selection needed no code change: as long as
`flashinfer`/`sgl_kernel`/`vllm` are absent (they wouldn't build without nvcc
anyway), every one of this repo's `is_flashinfer_installed()`-style switches
already falls to the Triton kernels this port verified in Milestones 0-2.

**The real work was everywhere else.** Six separate blockers, found one at a
time by actually running the engine and reading the next traceback, not by
grepping for `torch.cuda` up front (that list existed too, but it undersold
how much of the *hot path* was affected). In the order hit:

1. **`Engine.__init__`/`Scheduler.__init__` hardcode `torch.cuda.Stream`/
   `torch.cuda.set_stream`.** Runs on every engine boot, no way around it.
   Added `kernel/backend.py::device_module(device)` -- returns
   `getattr(torch, device.type)` -- and confirmed directly on this hardware
   that `torch.xpu` mirrors `torch.cuda`'s API exactly for every call this
   port needed: `Stream`, `Event` (including `enable_timing`/`elapsed_time`),
   `stream()`, `set_stream()`, `current_stream()`, `synchronize()`,
   `mem_get_info()`, `empty_cache()`, `reset_peak_memory_stats()`. Not an
   assumption -- each one was tried standalone before touching engine code.
   Fixed every hardcoded call site through this one seam: `engine.py`'s
   stream/event creation, `_sync_get_memory` (also hardcoded, and on the
   __init__ path via free-memory sizing), the rebuild-cache sync, the
   `forward_batch`/`_warmup_prefill` stream assert and timing events, and the
   matching set in `scheduler.py` (stream creation, the overlap-scheduling
   stream assert in `run_forever` -- the actual serving loop's default path
   -- and `shutdown`). `engine/graph.py::get_free_memory` (called
   unconditionally at startup regardless of graph settings) got the same
   fix. `GraphRunner`'s actual `torch.cuda.CUDAGraph()`/`torch.cuda.graph()`
   capture internals were deliberately left untouched -- capturing real CUDA
   graphs on a different vendor's hardware is a separate, later piece of
   work, not this milestone's scope, and it already self-disables cleanly at
   `cuda_graph_max_bs=0` before touching any CUDA-only call.
2. **`nvtx_annotate` (every model layer's forward is decorated with it) and
   one duplicate raw `torch.cuda.nvtx.range()` call in `engine/sample.py`**
   crashed immediately (`RuntimeError: NVTX functions not installed`) --
   Nsight/CUDA-only profiling markers, no XPU equivalent. Fixed by having
   the decorator return the undecorated function off CUDA (checked once at
   decoration time, so non-CUDA backends pay zero per-call overhead for a
   profiling feature they can't use), and by deleting the `sample.py`
   duplicate outright -- it was re-annotating the same call the decorator
   already covered, not doing anything the decorator didn't.
3. **`kernel/index.py`'s embedding gather** (`VocabParallelEmbedding.forward`,
   the literal first op of every model's forward pass) always used a
   `tvm_ffi`-JIT-compiled raw CUDA `.cu` kernel, unconditionally -- unlike
   every other kernel in this codebase, this one had no
   `is_flashinfer_installed()`-style switch and no Triton port at all.
   Fixed with a plain-ATen fallback (`index_select` is already a native,
   efficient gather on every backend; this needed no hand-written kernel),
   including the TP vocab-shard masking (`vocab_range`) the CUDA kernel
   implements, not just the common single-GPU case.
4. **`kernel/store.py`'s KV-cache store** (`mha_pool.py`'s `store_cache`,
   called on every prefill/decode step) -- the identical pattern: a raw
   CUDA `.cu` JIT kernel with no fallback. Fixed with `index_copy_`, a
   native per-row scatter on every backend.
5. **A dependency trap, not a code bug**: installing `flashlib==0.3.0`
   (a real, pinned `pyproject.toml` dependency, needed to even import
   `freetoken.layers`) pulled in `triton-windows` as a transitive
   dependency, which silently overwrote the Intel-patched `triton-xpu`
   package's files in-place (`ImportError: cannot import name 'intel' from
   triton._C.libtriton`) -- a working Triton install was reduced to a
   CUDA/CPU-only one with no error at install time. Fixed by uninstalling
   both and reinstalling `triton-xpu==3.8.0` explicitly from
   `https://download.pytorch.org/whl/xpu` (the index `torch==2.14.0+xpu`
   itself depends on it from). Worth remembering for any fresh venv on this
   port: installing an unrelated pinned dependency can silently break the
   Intel Triton backend if that dependency's own dependency tree pulls in a
   same-named-but-different `triton` package.
6. **`kernel/radix.py`'s `fast_compare_key`** (the radix prefix-cache's
   common-prefix-length lookup, hit on every finished request) failed to
   build -- not a CUDA/XPU issue at all, this is a pure-CPU `tvm_ffi` AOT
   C++ extension (`radix.cpp`), but the native build itself failed on this
   machine (`vswhere.exe` not on PATH from a manually-reconstructed MSVC
   environment). Rather than require a perfectly working native toolchain
   just to start the engine, `_load_radix_module()` now catches any build
   failure and falls back to a pure-Python/Torch implementation of the same
   common-prefix-length contract. A robustness fix applicable to any
   platform, not an Intel-specific one -- found here because this was the
   first time this port ran a request all the way to completion (the
   lookup only fires when a finished request's tokens get cached).

**Result**: a real prompt, tokenized, prefilled, decoded token-by-token via
the Triton sampling kernels from Milestone 2, through the real scheduler's
overlap loop, radix prefix cache, and paged KV cache, entirely on the Arc
B60. Output text is gibberish, as expected -- the test model has random
(untrained) weights; that's a correctness non-goal here. What mattered was
every non-Triton piece of the serving stack (stream/event handling, the
embedding table, the KV-cache write, the prefix-cache bookkeeping) running
without a single crash, silent wrong-answer, or CUDA-only code path left
in the hot loop. Tests: `tests/kernels/test_backend.py` (`device_module`),
`tests/kernels/test_index_xpu.py`, `tests/kernels/test_store_xpu.py`,
`tests/kernels/test_radix_compare.py`.

**Deliberately out of scope, and worth being honest about**: CUDA graph
capture (`engine/graph.py`'s `GraphRunner` internals) on non-CUDA hardware;
`ft checkpoint`'s FTW conversion path (`checkpoint/convert.py:197` hardcodes
`cuda:0` -- skippable for now since the loader auto-detects raw HF
safetensors, so conversion is optional, not required, to serve a model);
and every model-specific CUDA-only path outside a plain dense (non-MoE,
non-hybrid-attention) architecture's hot path -- `deepseek_v4`, `gemma4`'s
GGUF loader, `glm5_next`/`glm_moe_dsa`'s SWA/DSA pools, `qwen4_exp`'s
expert-offload prefetch streams, and vision-encoder weight streaming
(`models/weight_stream.py`) all still assume CUDA and were not touched --
each is real, separate follow-up work, not silently broken by this
milestone.

### Test configuration (applies to every number in this section)

**Hardware**: Intel Arc Pro B60 Graphics (24 GB VRAM, driver `32.0.101.8805`),
AMD Ryzen 5 3600 (6-core), 48 GB DDR4 system RAM, Windows 11 Pro (build 26200).
Single GPU, no multi-GPU/TP involved in any number below.

**FreeToken side**: `torch==2.14.0+xpu`, `triton-xpu==3.8.0`, Python 3.11.9,
this fork's `main` at the commit each number is attached to (see the git log
around this file's history for the exact SHA). Triton attention backend
(`attention_backend='triton'`), `cuda_graph_max_bs=0` (no graph capture on
this backend yet), single request, `bs=1` decode.

**llama.cpp side**: `llama-bench`/`llama-cli`, build `f3e8d149c` (version 9070),
Vulkan backend (`ggml-vulkan.dll`, not a dedicated Intel SYCL backend --
this machine's llama.cpp install only has RPC/Vulkan/CPU backends), `-ngl 999`
(fully offloaded), same physical GPU as above via Vulkan1.

Re-run either side with `benchmarks/bench_intel_xpu_generate.py` /
`benchmarks/bench_intel_xpu_moe_generate.py` or `llama-bench -m <gguf> -ngl 999`
to reproduce on different hardware -- the numbers below are only meaningful
relative to this specific machine.

### First real throughput numbers

Not a performance target or a comparison against any other hardware --
just the first honest measurement that the whole stack runs at a
reasonable speed, not just correctly. `benchmarks/bench_intel_xpu_generate.py`
(new; see `benchmarks/README.md`), a synthetic TinyLlama-1.1B-shaped dense
config (`hidden_size=2048`, 22 layers, GQA 32/4 heads, `head_dim=64`) with
`--dummy-weight` (only throughput is measured here, not output correctness
-- that's what `tests/kernels/*_xpu.py` check, against real references),
`cuda_graph_max_bs=0` (no CUDA graph capture on this backend yet, see
above), on the Arc B60:

- **Prefill**: 1024 tokens in 82.6 ms -> ~12,400 tok/s
- **Decode (bs=1)**: steady-state ~40 tok/s

Both numbers have real headroom left on the table -- no CUDA-graph-equivalent
capture on this backend yet (each decode step pays full Python/launch
overhead), and none of the Triton kernel configs in this port have been
tuned for Arc-series hardware specifically (the fixed launch configs
throughout this codebase, e.g. `moe_align.py`'s and `sampling.py`'s, were
chosen from H100 sweeps). This number is a baseline for future tuning work
to improve against, not a ceiling.

### llama.cpp comparison point (real MoE model, different weights -- read the caveat)

`llama-bench` (llama.cpp build `f3e8d149c`, Vulkan backend, `-ngl 999`) against
the real **Qwen3-Coder-30B-A3B-Instruct** GGUF (Q4_K_M, 17.35 GiB, 128 experts,
top-8, 48 layers) already present on this machine, on the same Arc B60:

- **Prefill (pp512)**: 1343 tok/s
- **Decode (tg128, bs=1)**: 93.4 tok/s

This is **not** a fair apples-to-apples number against FreeToken's dense-model
result above, for three separate reasons: different architecture (MoE vs
dense), different weights (real trained Q4_K_M quantized weights vs random
bf16), and different backend maturity (llama.cpp's Vulkan path is a mature,
tuned production backend; this Intel port is Milestone 3 of a from-scratch
effort). It's recorded here as a real, reproducible reference point on this
exact GPU, not a verdict. A true comparison needs FreeToken running the
*same* model at the *same* quantization, which needs either GGUF loading
support for this architecture (not yet in FreeToken, see the TODO list
below) or a real bf16/fp8 checkpoint of a comparable MoE model.

FreeToken's own MoE correctness path was checked separately (not against
this specific model) -- see the TODO list for why a like-for-like MoE
throughput number isn't in this table yet.

### First real MoE generation on Intel XPU

A full `LLM(...)` boot (`benchmarks/bench_intel_xpu_moe_generate.py`) of a
`Qwen3MoeForCausalLM` config -- same architecture as the real
Qwen3-Coder-30B-A3B-Instruct above, scaled to 2 layers / 8 experts / top-4 /
`hidden_size=256` so dummy bf16 weights are trivially small, `moe_strategy=
"fused"` -- ran cleanly end to end: model load, MoE routing, `moe_align`,
the fused-expert GEMM, prefill, decode, and shutdown, with zero crashes.
This is the real prize of the investigation above: the router/align/fused-
GEMM kernels this port verified in isolation in Milestone 2 now run
correctly together, through the actual engine, on Intel XPU.

- **Prefill**: 64 tokens in 1354.5 ms -> ~47 tok/s
- **Decode (bs=1)**: ~16 tokens in 82.3 ms -> ~182 tok/s

These numbers are not meaningful on their own -- a 2-layer, hidden_size=256
model is dominated by fixed per-request/per-step overhead, not real compute,
and the first prefill call pays a ~53s one-time Triton JIT compile for every
never-before-seen MoE kernel shape (subsequent calls are fast, matching the
pattern already seen in Milestone 3). They're recorded here as evidence the
path works, not as a throughput claim. A real MoE throughput number at a
scale worth comparing against llama.cpp's number above needs the
offload/hybrid backend (see TODO) since the real model's expert weights
don't fit resident on one Arc B60.

## TODO

- **Review [FlashML-org/FreeToken#79](https://github.com/FlashML-org/FreeToken/issues/79)
  (the 2026 Roadmap) against this port's direction.** As of this write-up, Intel/XPU
  isn't listed anywhere in the roadmap's "Hardware Support" section (only macOS/Metal,
  AMD/ROCm, and DGX Spark are). Worth noting from the issue's own comment thread: several
  commenters (for AMD hardware) explicitly prefer a Vulkan compute backend over a
  vendor-specific one (ROCm), citing broader hardware support and, on Windows, better
  measured performance than the vendor stack -- the same tradeoff this port's Triton-first
  approach sidesteps differently (portable Triton kernels + a device-generic dispatch seam,
  rather than a single cross-vendor compute API). One contributor
  ([dbourdea](https://github.com/dbourdea/freetoken-amd-strix-halo-paper)) has already done
  an independent AMD Strix Halo port outside the main repo, which is a useful precedent for
  how this Intel work could eventually be proposed, if it ever leaves private-fork status
  (per `AGENTS.md`: roadmap items are discussed with maintainers before implementation --
  nothing here has been proposed upstream yet).
- ~~A full `LLM()`/`Engine()` boot of a Qwen3-MoE config drove system RAM to its physical
  limit three times~~ **RESOLVED -- root cause was a bug in the benchmark script itself, not
  FreeToken.** `bench_intel_xpu_moe_generate.py`'s `_build_model_dir()` copied every file out
  of the shared HuggingFace Hub cache snapshot directory (`for f in snapshot.iterdir(): ...`)
  instead of only the intended tokenizer files. Because the real
  `Qwen/Qwen3-Coder-30B-A3B-Instruct` `config.json` had separately been fetched into that
  same shared cache earlier in the investigation (to read the real architecture for this
  script's defaults), every run silently copied that real 128-expert/48-layer config over
  the synthetic scaled-down one -- *after* `_write_config()` had just written the correct
  small version, so the printed "Built synthetic config" log line and the actual file on
  disk moments later disagreed. `create_model()`, `_make_dummy_weight_state_dict()`, and
  `model.load_state_dict()` were all independently verified correct and safe in isolation
  throughout this investigation (see the git history around this line) precisely because
  they were never the problem -- the model being constructed was never the small one this
  session intended. Fixed by copying only the named tokenizer filenames, and by writing the
  synthetic config *after* the tokenizer copy so nothing can overwrite it. A full small-scale
  MoE boot now runs cleanly end to end -- see the results below.

  **A separate, real, upstream driver bug was found along the way and is worth keeping the
  fix for regardless**: [pytorch/pytorch#177714](https://github.com/pytorch/pytorch/issues/177714)
  and [intel/intel-extension-for-pytorch#851](https://github.com/intel/intel-extension-for-pytorch/issues/851)
  document that Intel's Level-Zero driver, on Battlemage GPUs (Arc B-series, including this
  port's B60), can fail to raise a normal recoverable `torch.OutOfMemoryError` and instead
  crash the whole process fatally (`UR_RESULT_ERROR_DEVICE_LOST`), sometimes reporting an
  "allocated" figure larger than the device's actual total capacity -- confirmed by a
  PyTorch/Intel maintainer to be a driver issue, not a PyTorch one, already fixed for some
  Battlemage SKUs and not yet for others. The maintainer-endorsed workaround,
  `torch.xpu.set_per_process_memory_fraction(1.0)` called once early, is now applied in
  `gpu_select.py::bind_assigned_gpu()` for every XPU process this port starts -- it turns any
  future genuine OOM into a clean, catchable Python exception instead of a process crash (or
  worse, the kind of runaway system-memory pressure hit while chasing the bug above). Kept
  even though it wasn't the actual cause here, since it's cheap, upstream-endorsed, and a
  real safety improvement for any future genuine OOM on this hardware.
- ~~The offload/hybrid/cpu MoE strategies are entirely untested on XPU~~ **PARTIALLY DONE,
  see Milestones 7-8.** `--moe-strategy cpu` (every layer CPU-resident) works end-to-end --
  it never needs the zero-copy gather kernel `offload`/`hybrid` are still blocked on, since
  it skips `copy_missing()` entirely. That remaining gap (JIT-compiled CUDA `fast_index_copy`,
  no portable version exists) is a genuine next step, not vague follow-up -- it's what
  stands between "CPU offload works" and "*partial* GPU+CPU offload works." A real
  Qwen3-Coder-30B-A3B-scale throughput comparison against llama.cpp's number above would
  still need `offload`/`hybrid` working, since the full model's expert weights (~58 GB at
  bf16) don't fit resident on one Arc B60 even with attention/router on GPU alone.
- ~~Benchmark a broader range of real-world hardware profiles~~ **DONE for the strategies
  that work, see Milestone 8.** `detect_hardware()` now reports CPU core count, host
  RAM, and disk read speed, and a `/api/offload_sweep/*` job sweeps `--moe-strategy cpu`
  across real thread counts (plus one `offload`/`hybrid` config each, to demonstrate the
  Milestone 7 blocker with a live error instead of a guess). Sweeping `--moe-cache-size`
  meaningfully still needs `offload`/`hybrid` working first -- `cpu` ignores it entirely.
- **GGUF loading for arbitrary architectures** is itself an open upstream roadmap item
  (issue #79, under Quantization: "GGUF: support GGUF checkpoints and their quantization
  types across model architectures" -- unchecked). If/when that lands, it would let this
  port run the *exact* same Qwen3-Coder-30B-A3B-Instruct Q4_K_M weights llama.cpp used
  above, making a genuine apples-to-apples throughput comparison possible.

## Milestone 4 — DONE: first real served chat completion on Intel XPU (Windows)

Everything up to here ran through the offline `freetoken.llm.LLM` API directly --
never `ft serve`, the actual OpenAI-compatible HTTP server the desktop app and
any real client use. Booting `ft serve` on Windows surfaced two more real,
previously-unknown bugs, neither Intel/XPU-specific -- general Windows support
gaps in the serving path itself:

1. **`ipc://` ZMQ sockets have no Windows equivalent.** `ft serve`'s frontend/
   scheduler/tokenizer/detokenizer processes coordinate over five `ipc:///tmp/...`
   addresses; pyzmq raises `ZMQError: Protocol not supported` binding one on
   Windows, so the server never started at all. Fixed with `zmq_channel_addr()`
   (`scheduler/config.py`): POSIX keeps `ipc://`, Windows gets a deterministic
   loopback TCP port instead, derived via `hashlib` rather than the builtin
   `hash()` -- each of these processes is a separately-spawned interpreter on
   Windows (no fork), each with its own randomized `PYTHONHASHSEED`, so the
   binding and connecting sides would otherwise compute different ports for the
   supposedly-same address.
2. **uvicorn's Windows loop factory hardcodes `ProactorEventLoop`, breaking
   pyzmq's asyncio integration.** Every request into `FrontendAPI.listen`'s
   `recv_tokenizer.get()` hung until the client timed out, logging (server-side
   only, never surfaced to the caller) `RuntimeError: Proactor event loop does
   not implement add_reader family of methods required for zmq`. Setting the
   process-wide `asyncio` event loop policy does *nothing* here -- uvicorn's
   `asyncio_loop_factory` constructs `ProactorEventLoop` directly, bypassing
   the policy entirely. Fixed by passing `loop=asyncio.SelectorEventLoop`
   explicitly to both `uvicorn.run` and `uvicorn.Config` on Windows.

With both fixed: `ft serve` boots, loads a **real** (not dummy-weight) small
model -- `Qwen/Qwen2.5-0.5B-Instruct`, downloaded from Hugging Face -- on the
Arc B60 via the Triton path, and serves genuine, coherent chat completions
over its OpenAI-compatible API, both plain and streamed, exactly as a real
client (or the planned chat UI) would call it. This is the first output from
this port that isn't gibberish from random dummy weights -- an actual small
model, actually talking.

Not yet exercised: shell mode (`ft shell`, uses the same uvicorn-on-a-thread
path and should already benefit from fix 2 above, but untested), and `ft
serve`'s multi-GPU/TP paths (out of scope per this port's single-GPU-first
direction from the start).

## Milestone 5 — DONE: a real chat GUI, talking to the model over the network

`web/chat.html` -- a self-contained, dependency-free chat page (dark theme,
frosted-glass panels) that speaks directly to `ft serve`'s OpenAI-compatible
API: `/v1/models` for the connection/status chip, `/v1/chat/completions`
with `stream: true`, parsed as SSE and rendered incrementally. No build
step, no framework -- open it over any static file server (see
`web/README.md`) and point it at a running `ft serve`.

Tested for real against the Milestone 4 server (`Qwen2.5-0.5B-Instruct` on
the Arc B60): connects, shows the served model id and context length,
sends a message, and renders a real streamed response
token-by-token in the browser. This is the first time this port has been
driven through an actual GUI rather than curl or a Python script -- the
same shape of interaction a real user (or the planned VS Code extension)
would have.

Nothing about this page is Intel/XPU-specific; it's a plain OpenAI-
compatible client and would work identically against any `ft serve`
instance on any backend. The value of building it here was having a real,
usable way to talk to a model actually running on this port.

## Milestone 6 — DONE: in-browser hardware benchmark drives the recommendation

The landing page's static `weights_gb * k` fit heuristic was a guess about
what a given GPU can actually run; "Run benchmark" on `web/index.html` now
runs the real thing instead. For each catalog model it fetches just that
model's `config.json` from the Hub (a few KB, no checkpoint download) to get
its real `hidden_size`/`num_hidden_layers`/head counts, then runs
`benchmarks/bench_intel_xpu_generate.py` with those exact dimensions --
the same real-workload synthetic-weight throughput test used by hand
throughout this whole port -- via `web/launcher.py`'s new `/api/benchmark/*`
endpoints. A model that fails to boot (OOM) stops the run there, since every
larger catalog size needs strictly more VRAM.

Measured decode tok/s (bs=1) classifies each size as comfortable
(>= 8 tok/s) / tight (>= 3 tok/s) / too_large, overriding the static
heuristic for any model that's actually been benchmarked on this exact GPU.
Results persist to `docs/intel-port/benchmark_results.json`, keyed by GPU
name, and are committed and pushed the same best-effort way
`verified_models.json` is -- so the recommendation gets more accurate for
everyone over time, not just this one machine's session.

Every catalog card (benchmarked or not) also shows the exact `ft serve`
command for that model with a copy button, for anyone who wants to run it
in their own terminal instead of through this UI --
`--model-path` takes the bare HF repo id directly since
`freetoken.server.args` auto-resolves it via `modelscope.snapshot_download`
when it isn't already a local directory.

Tested for real on the Arc B60: benchmarked all four catalog sizes (0.5B
through 7B), all came back "comfortable" on this GPU's 24GB, decode
throughput ranging ~25-37 tok/s depending on size, and the headline
recommendation moved to the largest one (7B) as a result -- exactly the
"informed by real measurement, not a guess" behavior this milestone set
out to build.

## Milestone 7 -- IN PROGRESS: porting the MoE CPU-offload/hybrid path to XPU

Motivation: this port's benchmark only ever tested dense models fully
resident in GPU VRAM (Milestone 6). A real range of consumer hardware --
e.g. an 8GB card paired with a strong CPU and fast NVMe -- needs
`--moe-strategy offload`/`hybrid`: some experts stay CPU-resident (or in a
host-RAM LRU cache) instead of all living in VRAM. That path has never been
exercised on this backend at all; this milestone scopes and starts that
port. **Not complete** -- see "Where this stops" below.

### What "offload"/"hybrid" actually depends on

Three CUDA-only pieces, of increasing depth:

1. **`freetoken.kernel._pinned_tensor`** (`kernel/csrc/pinned_tensor.cpp`) --
   a compiled extension wrapping `cudaHostAlloc`/`cudaHostRegister`/
   `cudaHostGetDevicePointer`, used for exact-size pinned host allocations
   and (for the zero-copy path below) mapping a host address to one the GPU
   can dereference directly.
2. **`freetoken.kernel._cpu_moe`** (`kernel/csrc/cpu_moe/cpu_moe_ext.cpp`) --
   the actual CPU expert-GEMV compute (AVX512/scalar, ISA-dispatched), plus
   a CUDA-driver-specific async handshake so the GPU stream can wait on a
   CPU-computed result without a host-thread block: either
   `cuStreamWriteValue64`/`cuStreamWaitValue64` (CUDA driver stream-memory
   ops, the fast path) or `cudaLaunchHostFunc` (a callback-on-stream node,
   the fallback path). Neither has a Level-Zero/SYCL or `torch.xpu`
   equivalent.
3. **`fast_index_copy`** (`kernel/fast_index_copy.py`, JIT-compiled per call
   via `tvm_ffi`) -- the zero-copy gather kernel `OffloadMoeCache.
   copy_missing()` calls, **unconditionally, every decode step**, to pull
   newly-needed experts from the pinned host bank straight into the GPU
   slot cache without an explicit copy. This was initially assumed (from
   static reading) to be a prefill-only overlap optimization with an
   existing plain-copy fallback elsewhere in `offload_cache.py` -- running
   the real benchmark (see below) showed that's true for prefill overlap,
   but `copy_missing()`'s decode-time path has no such fallback and is not
   optional. It's a real CUDA C++ kernel, JIT-compiled through `nvcc` at
   runtime, not a Triton kernel -- there is currently no portable version
   of it at all.

Item 3 is the genuine, unscoped low-level R&D the previous session flagged:
writing an XPU/SYCL equivalent (or a Triton kernel that can gather from a
host-mapped pointer, if Triton-XPU's launcher even supports dereferencing
one) is real systems work, not attempted here.

### What this pass actually did

**Fixed two real, previously-undiscovered environment bugs**, found only by
trying to build these extensions for the first time on this Windows+XPU
box (they'd only ever been built on Linux+CUDA before):

- `torch.utils.cpp_extension.CUDA_HOME` is hardcoded to `None` on a `+xpu`
  torch build (`CUDA_HOME = _find_cuda_home() if (torch.cuda._is_compiled()
  and torch.version.cuda) else None` -- torch/utils/cpp_extension.py) --
  regardless of the `CUDA_HOME` env var. No amount of environment setup
  fixes this; it's baked into the wheel. Worked around, for local
  experimentation only, by installing the tiny `nvidia-cuda-runtime-cu12` /
  `nvidia-cuda-nvcc-cu12` PyPI wheels (headers + import libs + a few MB
  runtime DLL -- no GPU or driver needed) and monkeypatching
  `cpp_extension.CUDA_HOME` before `setup.py` reads it. **Not a supported
  build path** -- see "Reproducing the experimental build" below.
- `kernel/csrc/cpu_moe/cpu_moe_ext.cpp` doesn't compile under MSVC at all:
  `#include <windows.h>` (added for the `LoadLibraryA("nvcuda.dll")` driver
  probe) pulls in `windows.h`'s own `min`/`max` macros with no `NOMINMAX`
  guard, which silently corrupts every later `std::max`/`std::min` call in
  the translation unit into a syntax error. This file had apparently never
  actually been compiled on Windows before. Fixed with a one-line
  `#define NOMINMAX` before the include.

**Ported the Python-level device branching** so what those extensions
*can* do portably actually gets used on XPU instead of crashing:

- `kernel/pinned.py`: every public function now checks whether the CUDA
  extension is actually usable (`torch.cuda.is_available()` AND the
  extension imports) and falls back to plain `torch.empty(...,
  pin_memory=True)` otherwise -- confirmed working on torch==2.14.0+xpu.
  This alone fixed a real crash: `CpuMoeExecutor.__init__` calls
  `alloc_pinned_tensor()` unconditionally for its per-step IO buffers
  regardless of device, so without this fix construction fails immediately
  with `ImportError` on any machine where `_pinned_tensor` isn't built (which
  is every machine that hasn't run a successful `pip install -e .` --
  itself blocked without this milestone's `CUDA_HOME` workaround).
- `moe/cpu_executor.py`'s `decode_submit`/`decode_sync`: the CUDA async
  handshake (memops or `cudaLaunchHostFunc`) is now skipped entirely off
  CUDA; `decode_sync` instead calls the extension's own `run_task()` --
  the same synchronous "eager (non-graph)" submit+sync pair the C++ side
  already exposes for GraphRunner's warmup call, just used for every step.
  Correct, but no CPU/GPU overlap -- a real perf gap vs. CUDA, not a
  correctness one.
- `benchmarks/bench_intel_xpu_moe_generate.py`: added `--moe-strategy` (was
  hardcoded to `"fused"`) and `moe_cache_auto=True` (offload/hybrid need a
  sized expert cache; fused doesn't use one) so hybrid/offload are actually
  reachable for testing.
- Everything else the earlier static-analysis pass flagged
  (`offload_cache.py`'s prefill-overlap streams/events, `host_banks.py`'s
  pin-after-fill, `expert_banks.py`'s pin-banks branches, `fused.py`'s
  tuned-config lookup) turned out to need **no changes**: each is already
  gated behind `device.type == "cuda"` / `torch.cuda.is_available()` /
  `is not None` checks that are already false/empty on XPU, with an
  existing plain-copy or skip-the-optimization fallback already in place.
  Confirmed by reading each call site's guard, not assumed.

### Where this stops

Running the real benchmark (`--moe-strategy hybrid`, synthetic Qwen3-MoE
shape, 4 layers / 8 experts) on the Arc B60 got further than expected: the
engine boots on `xpu:0`, resolves `moe_strategy='hybrid'`, sizes the expert
cache via `--moe-cache-auto`, builds the `CpuMoeExecutor` (both native
extensions load and run), and completes prefill warmup (real Triton kernel
JIT, ~18s). It fails on the **first decode step**, inside
`OffloadMoeCache.copy_missing()`, trying to JIT-compile `fast_index_copy`
via `tvm_ffi.cpp.extension.load_inline` -- which itself calls
`_find_cuda_home()` and raises `RuntimeError: Could not find CUDA
installation` (this JIT path doesn't go through `torch.utils.cpp_extension`
at all, so the `CUDA_HOME` workaround above doesn't reach it, and wouldn't
help anyway since no real `nvcc`-compilable CUDA is being ported here).

This is exactly item 3 above: the zero-copy gather kernel that fetches
missing experts every decode step. There is no plain-copy fallback for it
in the current code, and writing one is real kernel-level work (either a
Triton kernel doing the gather from GPU-resident VRAM-only sources -- which
would mean restructuring `copy_missing()` to always land a full-layer copy
in VRAM first, rather than gathering piecemeal from a host-mapped pointer
-- or a genuine SYCL/Level-Zero native extension replicating the zero-copy
semantics). **This is the concrete next step**, not a vague "needs more
work": the call site is `offload_cache.py`'s `copy_missing()`
(`fast_index_copy_jit(...)`), and the fix is to give it a branch that does
an ordinary bank-to-slot `.copy_()` for the missing rows when
`fast_index_copy` isn't available, mirroring the pattern
`prefetch_prefill_layer` already uses for the prefill-overlap path.

### Reproducing the experimental build (not a supported workflow)

For continuing this specific investigation on this machine:

```bash
.venv/Scripts/python.exe -m pip install nvidia-cuda-runtime-cu12 nvidia-cuda-nvcc-cu12
# junction a fake CUDA_HOME: <fake>/include -> .venv/.../nvidia/cuda_runtime/include
#                            <fake>/lib     -> .venv/.../nvidia/cuda_runtime/lib/x64
# also junction .venv/.../nvidia/cuda_runtime/include/crt -> .../nvidia/cuda_nvcc/include/crt
#   (cudart headers reference crt/host_defines.h, which only ships in the nvcc package)
```

Then, with `vcvars64.bat` and `DISTUTILS_USE_SDK=1` applied, run a small
script that does `torch.utils.cpp_extension.CUDA_HOME = "<fake>"` *before*
executing `setup.py` (patching the env var alone does nothing -- see above)
and calls `setup(...)` with `sys.argv = ["setup.py", "build_ext",
"--inplace"]`. Copy `nvidia/cuda_runtime/bin/cudart64_12.dll` next to the
built `.pyd` so it's loadable (`_pinned_tensor`'s CUDA calls will still fail
at runtime with no real driver -- expected, and harmless since `pinned.py`
never calls into it off CUDA -- but `_cpu_moe`'s non-CUDA code paths, the
ones this milestone's Python fixes actually use, work).

### Update -- `--moe-strategy cpu` (every MoE layer on the CPU) actually works

Re-reading `layers/moe.py`'s decode dispatch turned up something the static
analysis missed: `_decode_routed()` branches on `cache.is_cpu_layer(layer_id)`
*before* it ever reaches `ensure_experts()`/`copy_missing()` --

```python
if cache.is_cpu_layer(self.layer_id):
    return executor.decode(self.layer_id, hidden_states, topk_weights, topk_ids)
```

-- and `--moe-strategy cpu` resolves `cpu_layer_ids = frozenset(range(num_moe_layers))`
(`engine.py::_resolve_cpu_layers`): *every* layer takes this branch, so
`copy_missing()` -- and the zero-copy `fast_index_copy` kernel inside it --
is never called at all for this strategy. `offload` and `hybrid` still hit
it (any layer not on the CPU still goes through the GPU slot-cache path),
but plain `cpu` doesn't need it in the first place.

Tested for real on the Arc B60 (synthetic Qwen3-MoE, 4 layers / 8 experts,
using this milestone's built extensions): **`--moe-strategy cpu` completes
load, warmup, prefill, and 16 decode steps with no crash, output correctly
shaped** -- the first successful run of any offload-family strategy on this
port. Real numbers (scalar ISA -- no AVX512 path detected on this CPU),
sweeping `--moe-cpu-threads`:

| threads | decode tok/s |
|---|---|
| 3  | 18.2 |
| 6  | 26.2 |
| 12 | 18.2 |

Throughput peaks around half the logical core count and *drops* at full
subscription -- consistent with this being memory-bandwidth-bound GEMV
(the executor's own design note in `cpu_executor.py` says as much: SMT
siblings only contend for a physical core's load ports) rather than
compute-bound, so oversubscribing hurts. This is real, useful data for
exactly the "low-VRAM card + strong CPU" scenario Milestone 6's TODO named,
achieved without needing the zero-copy kernel port at all.

## Milestone 8 -- DONE: CPU/RAM/disk hardware detection + a CPU-offload sweep tool

Milestone 6's benchmark only ever asked "does this model fit in VRAM."
`web/launcher.py`'s `detect_hardware()` now also reports `cpu_logical_cores`
(`os.cpu_count()`), `host_ram_total_gb`/`host_ram_free_gb` (`GlobalMemoryStatusEx`
on Windows, `os.sysconf` elsewhere), and `disk_read_mb_s` (a real, cached-once
sequential write+read probe against the Hugging Face cache's own drive --
approximate, since defeating the OS page cache portably isn't practical from
pure Python, but enough to tell a spinning disk from an NVMe). Shown in the
landing page's hardware card alongside the existing GPU/VRAM readout.

A new `/api/offload_sweep/*` job (mirroring the Milestone 6 benchmark job's
shape) runs `benchmarks/bench_intel_xpu_moe_generate.py` across a small
config matrix, sized from the real core count above: `--moe-strategy cpu` at
1/4, 1/2, and full thread count (the table above), plus one `offload` and one
`hybrid` config specifically to demonstrate -- with a real, current error,
not a guess -- that partial-GPU+CPU configs still hit the Milestone 7
blocker. Each failure is pattern-matched against that known error
(`fast_index_copy` / `Could not find CUDA installation` in the traceback,
or `_cpu_moe` failing to import) and labeled "blocked: ..." rather than a
bare "error," so the UI (and anyone reading the JSON) can tell a known,
documented gap apart from something new breaking. Surfaced on the landing
page as a "CPU-offload sweep (experimental)" section, clearly labeled as
such, right below the main benchmark.

Tested for real end-to-end through the actual browser UI, not just the API:
clicked "Run CPU-offload sweep," watched all five configs run live (three
`cpu` results with real tok/s, two `offload`/`hybrid` results correctly
reporting the Milestone 7 blocker), no console errors.

Not done, deliberately: sweeping `--moe-cache-size` was scoped in the
original TODO too, but it's a no-op for `cpu` (fixed two-layer buffer,
ignores it) and only matters for `offload`/`hybrid`, which don't run yet --
nothing to usefully sweep there until Milestone 7's blocker clears. Revisit
once it does.

## Milestone 9 -- DONE: benchmark results actually drive the launch command

Milestone 8's sweep found real numbers, but nothing used them: the copy-paste
command and the "Open chat" launch path both still always emitted plain
`ft serve --model-path <id> --cuda-graph-max-bs 0 --cors-origins "*"`, no
matter what any benchmark had measured. This closes that gap for the one
case that actually has something to tune -- MoE models -- while leaving
dense models (nothing to tune yet) unchanged.

**New "Find optimal settings" flow**, per MoE catalog model (added a second
catalog, `MOE_MODEL_CATALOG`, since a 58GB-class MoE model has nothing in
common with the dense heuristic `recommend()` already applies to
`MODEL_CATALOG` -- VRAM isn't even the right resource to check once
`--moe-strategy cpu` is in play):

1. Fetches the model's *real* architecture from its own HF `config.json`
   (same technique as Milestones 6/8 -- a few KB, no checkpoint download).
2. Estimates the real expert-bank footprint at bf16 from those real
   dimensions (`~3 x moe_intermediate x hidden` per expert x layers x
   experts) and checks it against this host's actual free RAM
   (Milestone 8's hardware detection) -- a real, honest "will this even fit"
   answer, computed before running anything.
3. Sweeps `--moe-cpu-threads` at a scaled-down depth/expert-count (same
   rationale as the MoE correctness benchmark's own docstring: per-expert
   GEMV cost doesn't depend on how many layers or experts exist, only on
   real per-expert dimensions, which stay real here) so the sweep itself
   stays safely within this machine's RAM regardless of whether the full
   model would fit.
4. Persists the winning flags to `docs/intel-port/optimal_configs.json`
   (keyed by GPU name x model id, committed and pushed the same way every
   other benchmark result in this fork is) -- `model_run_command()` and
   `launch_ft_serve()` both read this file and automatically append the
   winning flags from then on. "Run as-is" is just what happens when no
   entry exists yet; finding one doesn't require picking a different
   button later, the existing launch path picks it up on its own.

Tested for real on the Arc B60 against `Qwen/Qwen3-Coder-30B-A3B-Instruct`
(48 layers, 128 experts, top-8 -- fetched from its real config, not
guessed): correctly computed ~54GB of expert weights and correctly
determined that does **not** fit this machine's ~30GB free RAM, swept
`--moe-cpu-threads` at 3/6/12 anyway (18.2/26.2/24.8 tok/s -- consistent
with Milestone 7's finding that throughput peaks around half the logical
core count), picked 6 threads, and persisted
`--moe-strategy cpu --moe-cpu-threads 6`. Confirmed the landing page's copy
-paste command for this model immediately included those flags with no
further action, and that `launch_ft_serve()` reads the same file (verified
by inspecting `docs/intel-port/optimal_configs.json` and
`get_optimal_config()`'s lookup, not just the display string).

The MoE model card also surfaces the "won't fit" finding directly (in red,
not buried in a log line) and disables its launch button when
`fits_host_ram` is `false` -- this fork won't offer to start a multi-hour
download of a checkpoint it already knows can't run here. Deliberately not
attempted: actually downloading and serving the real 58GB checkpoint end to
end -- this machine's own free RAM rules it out, which is itself the
correct, honest result of this milestone's own check, not a gap in it.

## Milestone 10 -- DONE: split the landing page into three, plus a real bug fix

Everything (hardware, benchmark, sweep, MoE settings, recommendations,
search, chat launch) had accumulated onto one `index.html`. Split into three
pages linked by a shared nav bar:

- **`benchmark.html`** -- hardware detection, the dense-model benchmark (with
  the reasoning report now embedded inline via an `<iframe>` toggle instead
  of only a separate tab), the CPU-offload sweep, and "Find optimal
  settings" per MoE model. Measurement only, no launching.
- **`search.html`** -- the recommended-models catalog (now filterable by fit
  via a chip row: All/Comfortable/Tight/Too large/Verified), Hugging Face
  search, the MoE model list (with the actual launch buttons this time), and
  the download/launch flow. `index.html` is now a redirect stub to this
  page.
- **`chat.html`** -- unchanged except for the added nav bar.

`common.js` holds the hardware-card and running-banner logic shared between
`benchmark.html` and `search.html` (both use identical element ids for that
markup, so the same functions work unmodified on either page) -- avoids
maintaining two copies of `loadHardware()`/`checkRunning()` that could drift.

**Found and fixed a real, pre-existing bug while doing this**, not
introduced by the split: the running-status banner's `display:none`/`flex`
toggle never actually worked. `section.glass { display: flex; }` (element +
class, specificity 0-0-1-1) always beat the intended `.running-banner {
display: none; }` (class only, 0-0-1-0), so the banner's computed `display`
was `flex` regardless of whether `.visible` was applied -- confirmed via
`getComputedStyle` before and after the fix. It had silently been rendering
"Currently running" any time the section existed in the DOM since the
banner was first built (Milestone 5-era), just never definitively verified
at the "should be hidden" end of that check. Fixed by qualifying the
selector as `section.running-banner` (matches `section.glass`'s specificity,
declared later in the stylesheet so it wins the tie) in both pages that use
this markup.

Re-ran the dense benchmark, the CPU-offload sweep, and confirmed the
persisted MoE optimal-settings result all render correctly on the new pages,
and that `search.html` immediately reflects numbers `benchmark.html` just
produced (same backend, no page-specific state) -- verified for real in the
browser, not just by reading the split code.

## Milestone 11 -- DONE: flag unsupported architectures before download, add a real second MoE model

A real download attempt (`microsoft/Phi-tiny-MoE-instruct`, found via the
Search page's Hugging Face search, not the curated catalog) failed with
`ValueError: Model architecture PhiMoEForCausalLM not supported` -- a
correct engine error (this fork doesn't register that architecture at all),
but one only discoverable after a real download and a failed `ft serve`
launch. Two fixes:

**Search results now flag unsupported architectures before download.**
`search_hub_models()` passes `expand=["config"]` to `HfApi.list_models()`,
which returns each result's declared `architectures` in the *same* list
call -- no per-model `config.json` fetch needed. Checked against
`supported_architectures()`, which imports `freetoken.models.register`'s
own `_MODEL_REGISTRY` live (not a hardcoded copy that could drift as new
architectures land) -- the exact same lookup the engine itself does at load
time, not a guess. An unsupported result gets a red warning line and its
launch button disabled and relabeled "Unsupported architecture" -- checked
for both the not-yet-downloaded and already-cached cases (the second one
was missed on the first pass: a model downloaded before this fix existed
would show a working "Open chat" button that's just as doomed as
"Download & Chat" would have been -- fixed to disable both, while leaving
"Delete model" enabled so a wasted download like the one that triggered
this can actually be cleaned up from the UI).

**Added `openai/gpt-oss-20b` to `MOE_MODEL_CATALOG`** as a genuinely
testable second MoE model, alongside `Qwen3-Coder-30B-A3B-Instruct` (which
this hardware's 30GB RAM already ruled out in Milestone 9). gpt-oss ships
natively in MXFP4: real download size ~12.8GB against a similar total
parameter count that would be ~38GB+ at bf16, and `CpuMoeExecutor` already
supports `mxfp4_triton` as a first-class format (`_WFMT_IDS`), not just
bf16. Getting this right needed two real bugs fixed, both found by actually
running "Find optimal settings" against it, not by reading gpt-oss's config
in isolation:

- `fetch_moe_shape()` assumed Qwen3-MoE's field names (`moe_intermediate_size`,
  `num_experts`) unconditionally -- gpt-oss's config uses `intermediate_size`
  and `num_local_experts` for the same concepts. Now falls back across both.
- `_estimate_moe_expert_weights_gb()` assumed bf16 (2 bytes/param)
  unconditionally, which would have overestimated gpt-oss's real RAM need by
  ~4x and wrongly flagged it as not fitting. Now reads the checkpoint's own
  `quantization_config.quant_method` and uses ~0.53 bytes/param for a native
  `mxfp4` checkpoint, bf16 otherwise.

Also fixed, found while double-checking gpt-oss's real file listing: its
repo ships the same weights three times (root safetensors shards, an
`original/` reference-format copy, a `metal/` Apple-runtime copy) -- all
`.safetensors`/`.bin`, so the existing suffix-based download filter
couldn't tell them apart. `_run_download()` now also skips `original/` and
`metal/` path prefixes, avoiding a ~2x larger download than necessary for
this repo (and any other following the same convention).

Verified for real: `Find optimal settings` against `openai/gpt-oss-20b`
correctly reported ~9.4GB of expert weights (native precision) fitting this
host's ~33GB free RAM (`fits_host_ram: true` -- Milestone 9's Qwen3-Coder
entry, by contrast, correctly reports `false`), swept
`--moe-cpu-threads`, and persisted a working
`--moe-strategy cpu --moe-cpu-threads 12` command. Also verified the search
warning end-to-end in the browser for both the not-cached and
already-cached cases, and confirmed a normal supported search result
(`Qwen2.5-7B-Instruct`) is unaffected.

## Milestone 12 -- DONE: "Find optimal settings" works on any model, not just the catalog

Milestone 11 fixed `fetch_moe_shape()`/`_estimate_moe_expert_weights_gb()`
for gpt-oss's field names by hand -- correct, but exactly the "we cannot
build and test each one every time" trap: every new MoE family found via
search would have needed its own one-off patch. Two changes replace that
with something that scales:

**Declarative alias tables instead of one-off `.get(a, .get(b))` chains.**
Fetched real configs for every MoE-relevant architecture this fork actually
registers (`Qwen/Qwen3-30B-A3B`, `MiniMaxAI/MiniMax-M2`,
`deepseek-ai/DeepSeek-V3`, `zai-org/GLM-4.5-Air`/`GLM-4.6` -- not guessed)
and found three more real naming variants beyond gpt-oss's: DeepSeek and
GLM use `n_routed_experts` (plus `n_shared_experts` for their always-active
shared experts, now added to the weight-size total since those cost the
same host RAM as routed ones), and MiniMax uses `mlp_intermediate_size` for
the expert width where `intermediate_size` is instead its *dense*-path
width -- using the generic field there would have silently sized MiniMax
wrong. `fetch_moe_shape()` now resolves every field through an alias tuple
(`_MOE_EXPERT_COUNT_FIELDS`, `_MOE_INTERMEDIATE_FIELDS`, etc.) with a clear
`ValueError` naming exactly which aliases it tried when none match, instead
of a bare `KeyError`. Quantization sizing became a lookup table too
(`_QUANT_BYTES_PER_PARAM`: mxfp4/nvfp4 ~0.53, fp8 variants 1.0, bf16
default 2.0) instead of a single `if quant_method == "mxfp4"` special case.
Adding a new architecture's naming from here is one alias added to one
tuple, not a new function.

**"Find optimal settings" now appears on Hugging Face search results, not
just the two curated `MOE_MODEL_CATALOG` entries.** The backend pipeline
(`fetch_moe_shape`/`_run_find_optimal`/`optimal_configs.json`) was already
generic per-model-id; the gap was that `search_hub_models()` never told the
frontend which search results were MoE at all. `expand=["config"]` on the
Hub's `list_models` turned out to be an unreliable signal for this --
confirmed empirically: the same query returns `n_routed_experts` for some
results and omits it for others, so an `is_moe` check against that payload
alone falsely reported `zai-org/GLM-4.5-Air` as dense. Fixed by probing
each not-already-ruled-out result with a real `fetch_moe_shape()` call
(one actual `config.json` fetch, the same accurate parsing used everywhere
else) -- parallelized across up to 8 threads since these are independent,
I/O-bound requests with nothing to race on, cutting a 15-result search from
~11s sequential to well under a second once anything's cached. Every search
result also now gets a real copy-paste command (merging any already-found
optimal settings), matching the catalog cards.

Verified for real, on an architecture never touched by this fork's code
before this test: searched `GLM-4.5-Air`, clicked "Find optimal settings"
on the un-cataloged Hub result, and it correctly fetched GLM-4.5-Air's real
shape (128 routed + 1 shared expert, `moe_intermediate_size=1408`, 46
layers), estimated ~191GB of expert weights at bf16 (GLM-4.5-Air declares
no quantization), correctly flagged that as not fitting this host's RAM,
swept anyway for a real number (10.1 tok/s at 12 threads), and persisted
it -- with the search result immediately showing the measured number, the
RAM warning, and a disabled download button, all without a single
line of model-specific code added for this family.

## Milestone 13 -- DONE: choose where models download to, and see what's on disk from any location

Every download previously went to `hf_hub_download()`'s hardcoded default
(`HF_HOME`, else `~/.cache/huggingface/hub`), with no way to point a large
checkpoint at a different drive. `web/launcher.py` now has a small
`web/storage_settings.json` (machine-local, gitignored -- which disk to use
is a per-machine choice, unlike the `docs/intel-port/*.json` feedback-loop
files that get committed) recording the active `cache_dir` plus every
directory ever selected. `set_active_cache_dir()` creates the folder if
needed and remembers it; `_run_download()` passes the active `cache_dir`
straight through to `hf_hub_download()` -- no reimplementation of HF's own
cache layout.

Switching locations doesn't strand older downloads: `get_cached_models()`
and `delete_cached_model()` now call `scan_cache_dir()` once per every
directory this app has ever pointed at (`_all_cache_dirs()`), not just the
current one, so "Open chat"/"Delete model" keep working for a model
downloaded before the location was changed. New `/api/storage`
GET/POST endpoints and a "Model storage" card on the Search page (path
display, "Change..." reveals a text input, Save/Cancel) expose this --
verified end to end: pointed storage at a fresh folder, confirmed
`/api/storage` reported it as `effective_dir`, then confirmed `/api/cached`
still listed every model previously downloaded to the default cache
location, unaffected.

Two follow-up bugs found while using this feature:

- A path pasted with quotes around it (`"F:\models"`, a habit from quoting
  paths on a command line) hit `[WinError 123]` -- quote characters aren't
  legal in a Windows path at all, `mkdir()` just fails outright. Fixed by
  stripping wrapping `'`/`"` in both the frontend (before the request goes
  out) and the backend (`api_storage_set`, since the endpoint isn't only
  reachable from that one input field).
- A real crash: downloading `logic65/Qwen3.8-Whittle-MoE-27B-A17.8B-GGUF`
  "succeeded" (the .gguf-suffix skip in `_run_download` already excluded
  the actual weight files, so it only fetched the README) and `ft serve`
  then crashed with "Should have a `model_type` key in its config.json" --
  a GGUF-only repo has no `architectures` field to check, so the existing
  unsupported-architecture warning reported it as "unknown" instead of
  "unsupported" and let the download proceed. Fixed with a second,
  independent signal: `list_models(expand=["library_name"])` reliably
  reports `"gguf"`/`"mlx-lm"`/etc. for repos in those formats (confirmed
  against a real GGUF repo and a real MLX repo), Hub-wide, regardless of
  what config.json does or doesn't contain. `_unsupported_reason()` now
  checks format before falling back to the architecture check, and the
  search page's warning message/reason moved server-side (`unsupported_reason`
  field) instead of being built client-side from just the architecture name,
  so it reads correctly for either kind of block. `_run_download()` also
  gained a defense-in-depth check -- if literally no `.safetensors`/`.bin`
  sibling survives the skip filters, it errors before downloading anything,
  rather than "succeeding" with just docs.

## Milestone 14 -- DONE: GGUF models via llama.cpp, as a second on-demand engine

GGUF was blocked outright in Milestone 11/13 (no loader for it in `ft serve`).
This machine already has real `llama-server`/`llama-cli` binaries installed
(winget, v9070, Vulkan + CPU backends -- no SYCL, so it won't match `ft
serve`'s native XPU path, but it works and GGUF quants are usually a quarter
the size of the bf16 catalog entries, so it opens up models that don't fit
here any other way). `web/launcher.py` now manages `llama-server` as a
second, completely independent serving backend alongside `ft serve`, chosen
per model by `search_hub_models()`'s new `engine` field.

**Load-on-demand, one server at a time.** `_stop_current_serve_locked()`
(renamed from the ft-only `_stop_current_ft_serve_locked`) kills whatever's
running, ft serve or llama-server, before either `launch_ft_serve()` or the
new `launch_llama_server()` starts a replacement -- so there's never more
than one model loaded regardless of which engine it needs, the same
"unload the old one first" rule that already existed for ft-to-ft switches,
just no longer engine-specific. `_note_engine_switch_locked()` appends one
log line ("Switching from ft to llama_cpp -- first load after a backend
switch takes a little longer...") whenever the new engine differs from the
old one -- surfaced for free through the existing log-tail polling both
`startFlow`/`openCachedModel` already do, no separate UI plumbing needed.
llama-server has no single clean "ready" stdout line worth grepping for
across versions, so `_llama_server_monitor()` polls its `/health` endpoint
instead, the same signal a real client would use.

**GGUF detection had to stop trusting the Hub's list API a second time.**
`expand=["library_name"]` looked like the fix for Milestone 13's
architecture-blind spot, but re-running the exact same search confirmed it's
just as unreliable as `expand=["config"]` was: genuinely-GGUF repos
(bartowski, lmstudio-community) came back `library_name=None`, and one came
back `"transformers"` outright. Fixed by folding a real per-repo
`model_info()` call into the same parallelized probe pass that already
existed for `is_moe` detection -- one direct call now settles GGUF (via
`library_name` *and* a real `.gguf` file-listing check), MLX/other blocked
formats (`library_name` from a direct call is accurate, confirmed against a
real MLX repo the list endpoint got wrong), and `is_moe`, at no extra
network cost over what Milestone 12 was already doing.

**A GGUF repo is a menu of re-quantizations, not one checkpoint.**
`list_gguf_variants()` groups a repo's `.gguf` siblings by quant (handling
split files named `-00001-of-00004.gguf` etc. -- llama.cpp loads those by
being pointed at part 1 and finding the rest itself, as long as they're all
in the same folder). The search page's GGUF results get a "Choose a
quant..." button instead of a single download button, opening an inline
list (`/api/gguf_variants`) with each quant's real size; picking one calls
`/api/gguf_download` (downloads exactly that quant's files, reusing the
existing `/api/download/{job_id}` polling/cancel machinery) then
`/api/gguf_launch`. `get_cached_models()` groups cached `.gguf` files the
same way and defaults to the smallest one already on disk.

Verified end to end on real hardware: searched `Qwen2.5-0.5B-Instruct-GGUF`,
downloaded the Q2_K quant (~0.39 GB), launched it via `llama-server`, got a
real chat completion back through its OpenAI-compatible API, then launched
a regular ft-serve model on top of it -- confirmed the switch note appeared,
llama-server was killed cleanly (no port conflict), and ft serve reached
"ready" normally, before unloading and deleting the test download.

## Milestone 15 -- DONE: recommend a quant, don't just list sizes

The obvious follow-up question to "which quant do I want" has a real,
hard-to-answer tradeoff: quality drops off at both ends -- too few
parameters, or too aggressive a quantization of the parameters you do
have -- and this tool has no way to *measure* quality (that needs a real
perplexity eval, a full dataset pass per quant, per model, which is exactly
the per-model manual work Milestone 12 was written to stop requiring).
`_GGUF_QUANT_QUALITY_ORDER` encodes the llama.cpp community's established
worst-to-best ordering instead (quality rises with bit-depth, plummets
below ~4 bits, flattens above ~6) as a stand-in, the same role
`_QUANT_BYTES_PER_PARAM` already plays for size. `_gguf_quant_info()` parses
a variant's quant token out of its filename via a longest-match-first regex
(so "Q4_K_M" matches before the "Q4_K" substring inside it) and looks up its
rank.

`recommend_gguf_variant()` then answers the actual question: the
highest-quality quant whose size still leaves a 15% margin in this
machine's combined free VRAM + free RAM (the sum, not VRAM alone --
llama-server's `-ngl auto`/`--fit on` will split a model across both,
unlike `ft serve`'s VRAM-only KV allocation). Falls back to the smallest
variant if literally nothing fits, rather than recommending the biggest
(worst-fitting) file just because the pool is nonempty. Both
`/api/gguf_variants` (the search-page picker, which now highlights the
recommended row and pre-labels it) and `get_cached_models()` (so "Open
chat" on a multi-quant-cached repo opens the best-fitting one, not the
smallest-by-convention default from Milestone 14) call it -- one function,
same answer everywhere it matters.

## Milestone 16 -- DONE: speculative-decoding prototype for the GGUF path, and a real deadlock caught while building it

Prompted by comparing this project's benchmarking against
[draftbench](https://github.com/alexziskind1/draftbench), a tool dedicated to
exactly one question: which small "draft" model, run alongside a big
"target" one, gives llama.cpp's speculative decoding the best speedup.
`launch_llama_server()` now accepts an optional `draft_gguf_path`, passed
straight to `llama-server --model-draft`. `run_spec_decode_sweep()` answers
draftbench's question the same measure-don't-guess way the rest of this
file does: launches the target alone for a baseline `/completion` request
(reading llama-server's own `timings.predicted_per_second`), then once per
candidate draft with `--model-draft` set, reading the same timings plus
`draft_n`/`draft_n_accepted` for a real acceptance rate -- no separate
bench script, llama-server already reports everything needed. `best` is
only ever a draft that actually beat the baseline; returning "the fastest
of the losers" would read as a recommendation to use a draft model that
makes things worse. The search page's cached-GGUF-model card gets a
"Speculative decoding..." panel listing every *other* cached GGUF model as
a checkbox candidate (no separate download step -- reuses whatever's
already on disk) and prints the same measured comparison inline.

**A real, previously-undetected deadlock**: the first live test (a
Qwen2.5-1.5B target with a Qwen2.5-0.5B draft, both real downloads) hung
`launch_llama_server()` forever, and took `/api/launch/status` down with it
(same `_serve_lock`). Cause: `_append_log()` acquires `_serve_lock` itself,
and the draft-model log line was written from inside a block that already
held that same non-reentrant lock -- a plain self-deadlock. Fixed by
appending directly to `_serve_state["log_tail"]` instead of going through
`_append_log()` there. Grepping for other callers found the *identical*
bug already existed in `launch_ft_serve()`'s "using a previous benchmark's
settings" log line, unnoticed since Milestone 9 introduced it -- meaning
launching gpt-oss-20b, Qwen3-Coder-30B-A3B, or GLM-4.5-Air (every model
with a persisted `optimal_configs.json` entry) had been silently hanging
the whole launcher on every attempt. Fixed the same way. Both were only
findable by actually driving the flow end-to-end against real models and
noticing the launcher itself stopped responding, not by reading the code.

Verified for real: with the fix, the sweep completed cleanly, `/api/launch/
status` stayed responsive throughout, and the measured result was itself a
correct instance of draftbench's own documented finding -- this test's
target was already fast (~160 tok/s on real hardware, no CPU-offload
needed), so the draft model made it 21-92% *slower* despite a genuinely
good ~92% acceptance rate, and the tool correctly reported "no draft model
beat the baseline" rather than recommending one anyway.

**Follow-up**: that same testing session's repeated launches of the same
model each produced their own `chore(verified-models): ... confirmed
working` commit, auto-pushed to GitHub every time -- `record_verified_model`
always bumped `verified_at` to the current timestamp before writing, so the
file was never byte-identical to what's already committed and
`_commit_and_push_verified`'s own diff check never had anything to skip.
Fixed by reusing the existing entry (old timestamp included) whenever
`weights_gb`/`fit`/`gpu`/`backend` are unchanged from what's already
recorded, so relaunching an already-verified model on the same hardware
writes nothing and pushes nothing. Verified: relaunching
`Qwen/Qwen2.5-0.5B-Instruct` a second time logged "no change to push
(already recorded identically)" and produced no new commit.

**Follow-up 2**: driving the speculative-decoding panel end to end through
the actual browser (not just direct API calls) reproduced the real failure
this was prototyped against -- the very first sweep's baseline benchmark hit
`[WinError 10054] An existing connection was forcibly closed`, failing the
whole sweep on what turned out to be a one-off transient reset (a retry
succeeded immediately). `_bench_llama_completion()` now retries up to 3
times with a 2s pause on any `OSError` (covers both `URLError` and
`ConnectionResetError`, both `OSError` subclasses), logging each retry to
the same log_tail the UI already streams so a slow llama-server start isn't
silently swallowed. Verified with 4 consecutive real sweeps after the fix
(none happened to hit the reset again, but confirmed no regression) and
confirmed the earlier verified-model dedup fix correctly still allows a
genuinely different quant (Q4_K_M's real 0.46 GB vs an earlier Q2_K test's
0.39 GB) to produce its own commit rather than treating it as a duplicate.

## Milestone 17 -- DONE: speculative decoding joins the optimal-settings flow, not a side feature

The prototype (Milestone 16) measured a real speedup (or lack of one) but
threw the result away after showing it once -- every reopen meant re-running
the sweep. Brought into the same "found once, applied automatically after
that" loop `launch_ft_serve`'s CPU-thread sweep already uses:

- `run_spec_decode_sweep()` now persists a real win to `optimal_configs.json`
  (`{"engine": "llama_cpp", "draft_model_id", "draft_gguf_path", "decode_tok_s",
  "speedup_pct", "acceptance_rate", "found_at"}`), keyed by gpu name -> target
  model_id, same store and same auto-commit-and-push helper the ft-serve side
  already uses (`_commit_and_push_optimal`, unchanged -- it only ever cared
  about the file path and a commit message, not the shape inside).
- `launch_llama_server()` takes a new `use_persisted_draft` flag (default
  True): with no explicit `draft_gguf_path`, it looks up a persisted winner
  for this model+GPU and applies it automatically, the same way
  `launch_ft_serve` auto-applies persisted `extra_args` -- but falls back to
  no draft if that file's been deleted since it was found, rather than
  crashing `llama-server` on a missing `--model-draft` path. The sweep's own
  baseline launch passes `use_persisted_draft=False` explicitly: measuring
  "no draft" is the entire point of that one call, so it must never silently
  apply an earlier sweep's winner to itself.
- The search page's cached-GGUF-model card shows a persisted win inline
  ("Optimal settings found: 0.5B Q4_K_M as a speculative-decoding draft --
  220.5 tok/s (+30.2%)..."), and the panel's button reads "Find optimal
  settings" or "Re-run optimal-settings search" depending on whether one's
  already on file -- matching the MoE thread-sweep button's exact wording
  and behavior. The candidate checklist is now pre-checked (every other
  cached GGUF model, by default) so the common case is one click, not a
  manual selection every time.

Verified end to end: real sweep against the same fast local target found
(correctly) that no draft beat baseline and persisted nothing; a synthetic
winning entry written directly to `optimal_configs.json` (to exercise the
"found" path without needing a slow enough real target model on hand)
rendered the inline note and the "Re-run" label correctly, and a plain
`/api/gguf_launch` call with no `draft_gguf_path` picked it up automatically
-- confirmed via the actual `llama-server` process's command line showing
`--model-draft` set to the persisted path, unprompted.
