"""Isolation probe 3/3 for the moe_align.py XPU investigation: do many CTAs
concurrently atomic_add-ing into the same shared buffer produce a correct
total (the pattern _fill_and_count relies on across ~20 CTAs)? RESULT: yes,
correct -- exact expected sum and even distribution. See ../README.md for
the full writeup.

None of these three probes reproduce the bug _fill_and_count actually hits
(a completely empty histogram/counts buffer) -- the real kernel combines
all three of these in one launch, and something about that specific
combination, not any single piece, is where this still breaks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _multi_cta_atomic(out_ptr, N, BINS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    bin_idx = offs % BINS
    tl.atomic_add(out_ptr + bin_idx, 1, mask=mask)


if __name__ == "__main__":
    N, BINS, BLOCK = 5000, 32, 256
    out = torch.zeros(BINS, dtype=torch.int32, device="xpu")
    grid = (triton.cdiv(N, BLOCK),)
    _multi_cta_atomic[grid](out, N, BINS=BINS, BLOCK=BLOCK)
    print("multi-CTA atomic sum:", out.sum().item(), "expected:", N)
    print("first 5 bins:", out[:5].tolist())
