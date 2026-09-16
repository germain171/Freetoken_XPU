"""kernel/triton/norm.py on Intel XPU (Milestone 2 of the Intel-port effort).

This file's math (tl.math.rsqrt, tl.sum, tl.load/store) has no NVIDIA-specific
ops in it, and its one CUDA import (triton.language.extra.cuda's PDL helpers)
is already correctly gated off on non-Hopper hardware via is_sm90_supported()
-- which itself degrades cleanly on XPU rather than raising, since it goes
through torch.cuda.is_available() and returns None/False, not an exception.
So the theory going in was "this should just work, unmodified" -- these tests
are what actually confirms that against real hardware instead of the theory.

See docs/intel-port/README.md for what did and didn't need changing."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    inv = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 * inv * w.float()).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(4, 256), (17, 768)])  # 17: odd row count, no clean tiling
def test_rmsnorm_matches_reference_on_xpu(dtype: torch.dtype, shape: tuple[int, int]) -> None:
    from freetoken.kernel.triton.norm import rmsnorm

    torch.manual_seed(0)
    rows, hidden = shape
    x = torch.randn(rows, hidden, device="xpu", dtype=dtype)
    w = torch.randn(hidden, device="xpu", dtype=dtype)

    out = rmsnorm(x, w, eps=1e-6)
    expected = _reference_rmsnorm(x, w, eps=1e-6)

    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


def test_fused_add_rmsnorm_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.norm import fused_add_rmsnorm

    torch.manual_seed(0)
    rows, hidden = (8, 512)
    x = torch.randn(rows, hidden, device="xpu", dtype=torch.bfloat16)
    residual = torch.randn(rows, hidden, device="xpu", dtype=torch.bfloat16)
    w = torch.randn(hidden, device="xpu", dtype=torch.bfloat16)

    expected_residual = x.float() + residual.float()
    expected_out = _reference_rmsnorm(expected_residual.to(torch.bfloat16), w, eps=1e-6)

    fused_add_rmsnorm(x, residual, w, eps=1e-6)  # in-place: residual <- x+r, x <- norm(residual)

    torch.testing.assert_close(residual.float(), expected_residual, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x, expected_out, atol=2e-2, rtol=2e-2)


def test_gemma_rmsnorm_applies_one_plus_w_on_xpu() -> None:
    """Gemma semantics store (scale - 1); rmsnorm's w and gemma_rmsnorm's w=0
    on the same input must agree once you account for the +1 -- a real check
    that GEMMA's compile-time branch takes effect, not just that the kernel runs."""
    from freetoken.kernel.triton.norm import gemma_rmsnorm, rmsnorm

    torch.manual_seed(0)
    x = torch.randn(4, 128, device="xpu", dtype=torch.bfloat16)
    zeros = torch.zeros(128, device="xpu", dtype=torch.bfloat16)
    ones = torch.ones(128, device="xpu", dtype=torch.bfloat16)

    plain = rmsnorm(x, ones, eps=1e-6)
    gemma = gemma_rmsnorm(x, zeros, eps=1e-6)  # w=0 -> (1+w)=1, same effective scale as plain's w=1

    torch.testing.assert_close(plain, gemma, atol=2e-2, rtol=2e-2)
