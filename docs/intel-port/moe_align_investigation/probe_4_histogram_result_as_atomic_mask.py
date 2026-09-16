"""Isolation probe 4: the actual root cause of the large-path bug.

tl.atomic_add(ptr, h) where h = tl.histogram(...) works fine unmasked.
tl.atomic_add(ptr, h, mask=h > 0) -- using the histogram's OWN output to
build the mask -- silently zeros the whole result on Intel's backend.
An unrelated self-referential mask (see probe_2) works fine, so this is
specific to a mask built FROM a tl.histogram() result feeding an atomic_add,
not "self-referential masks" or "atomics" in general.

This is the fix applied in moe_align.py: the (h > 0) clause (a pure
zero-add-skip optimization, correctness-neutral to omit) is now gated to
CUDA only via a SKIP_ZERO_BINS constexpr."""

import torch
import triton
import triton.language as tl


@triton.jit
def _hist_store(x_ptr, out_ptr, N: tl.constexpr, BINS: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, N))
    h = tl.histogram(x, BINS)
    tl.store(out_ptr + tl.arange(0, BINS), h)


@triton.jit
def _hist_atomic_unmasked(x_ptr, out_ptr, N: tl.constexpr, BINS: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, N))
    h = tl.histogram(x, BINS)
    tl.atomic_add(out_ptr + tl.arange(0, BINS), h)


@triton.jit
def _hist_atomic_masked_by_h(x_ptr, out_ptr, N: tl.constexpr, BINS: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, N))
    h = tl.histogram(x, BINS)
    le = tl.arange(0, BINS)
    tl.atomic_add(out_ptr + le, h, mask=h > 0)  # <- this specific pattern breaks


if __name__ == "__main__":
    torch.manual_seed(0)
    BINS, N = 4, 16
    x = torch.tensor([0, 0, 1, 2, 2, 2, 3, 0, 1, 1, 0, 1, 2, 3, 3, 3], dtype=torch.int32, device="xpu")

    out1 = torch.zeros(BINS, dtype=torch.int32, device="xpu")
    _hist_store[(1,)](x, out1, N=N, BINS=BINS)
    print("tl.store(h):                 ", out1.tolist())

    out2 = torch.zeros(BINS, dtype=torch.int32, device="xpu")
    _hist_atomic_unmasked[(1,)](x, out2, N=N, BINS=BINS)
    print("tl.atomic_add(h), no mask:   ", out2.tolist())

    out3 = torch.zeros(BINS, dtype=torch.int32, device="xpu")
    _hist_atomic_masked_by_h[(1,)](x, out3, N=N, BINS=BINS)
    print("tl.atomic_add(h, mask=h>0):  ", out3.tolist(), " <- broken, should be [4,4,4,4]")
