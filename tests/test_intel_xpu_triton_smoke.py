"""Milestone 0 of the Intel-port effort, as a real regression check.

See docs/intel-port/README.md for the full story: Triton bundles Intel's own
intel-xpu-backend-for-triton driver once torch-xpu is installed, no separate
toolchain needed -- but the driver JIT-compiles a native helper on first use
and needs a C compiler on PATH to do it (on Windows: an active MSVC
environment; see docs/intel-port/test_vecadd.py for the standalone repro of
that gotcha).

This test is the thing that would have told us immediately if a torch/triton/
driver update ever broke XPU support again, instead of that surfacing as a
confusing failure three milestones later."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def test_triton_vector_add_matches_native_on_xpu() -> None:
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

    torch.manual_seed(0)
    size = 98432
    x = torch.rand(size, device="xpu")
    y = torch.rand(size, device="xpu")
    out = torch.empty_like(x)

    grid = lambda meta: (triton.cdiv(size, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, out, size, BLOCK_SIZE=1024)

    torch.testing.assert_close(out, x + y)
