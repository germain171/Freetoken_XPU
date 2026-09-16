"""Isolation probe 1/3 for the moe_align.py XPU investigation: does
tl.histogram() alone produce correct results? RESULT: yes, correct.
See ../README.md for the full writeup."""

import torch
import triton
import triton.language as tl


@triton.jit
def _hist_kernel(x_ptr, out_ptr, n_valid, N: tl.constexpr, BINS: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs, mask=offs < n_valid, other=BINS - 1)
    h = tl.histogram(x, BINS)
    tl.store(out_ptr + tl.arange(0, BINS), h)


if __name__ == "__main__":
    x = torch.tensor([0, 0, 1, 2, 2, 2, 3, 0, 1, 1], dtype=torch.int32, device="xpu")
    out = torch.zeros(4, dtype=torch.int32, device="xpu")
    _hist_kernel[(1,)](x, out, 10, N=16, BINS=4)
    print("histogram result:", out.tolist())
    print("expected:        [3, 3, 3, 1] (plus 6 masked-out lanes landing in bin 3)")
