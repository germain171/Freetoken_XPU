"""Isolation probe 2/3 for the moe_align.py XPU investigation: does a masked
VECTOR tl.atomic_add (not a scalar one) work correctly on a single CTA?
RESULT: yes, correct. See ../README.md for the full writeup."""

import torch
import triton
import triton.language as tl


@triton.jit
def _atomic_kernel(out_ptr, BINS: tl.constexpr):
    le = tl.arange(0, BINS)
    h = le + 1  # nonzero vector: [1,2,3,4]
    mask = (le < BINS) & (h > 0)
    tl.atomic_add(out_ptr + le, h, mask=mask)


if __name__ == "__main__":
    out = torch.zeros(4, dtype=torch.int32, device="xpu")
    _atomic_kernel[(1,)](out, BINS=4)
    print("atomic_add result:", out.tolist())
    print("expected:         [1, 2, 3, 4]")
