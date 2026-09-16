"""kernel/triton/activation.py on Intel XPU (Milestone 2 of the Intel-port effort).

The one file in this port that needed real numerics work, not just a
guard relaxed or a kwarg fixed: _fast_tanh/_fast_ex2 used raw NVIDIA PTX
inline assembly (tanh.approx.f32, ex2.approx.f32) -- real GPU machine
code, not portable Triton, used by every activation variant except plain
GELU (erf).

Fix: both helpers now take a USE_FAST_PTX: tl.constexpr, resolved once in
Python via kernel.backend.default_device_type() == "cuda". CUDA keeps the
original raw-PTX fast-approximation path unchanged (no performance
regression on the platform this was tuned for); everywhere else falls
back to portable primitives confirmed correct on Intel XPU first:
libdevice.tanh (exact, not the hardware approximation) and tl.exp2 (a
portable core-Triton op, not a libdevice/CUDA-specific one -- already
used elsewhere in this codebase, e.g. causal_conv1d_triton.py).
libdevice's own fast_tanhf/fast_expf were checked and are NOT implemented
on Intel's backend (AttributeError), which is why exact libdevice.tanh /
tl.exp2 were used instead of chasing a portable "fast" path.

Covers all five variants: SILU, GELU (erf -- unaffected by any of this,
tested anyway since it shares the kernel and launch path), GELU_TANH,
SWIGLUOAI, and SWIGLU_CLAMP."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_silu_and_mul(x):
    d = x.shape[-1] // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    return (torch.nn.functional.silu(gate) * up).to(x.dtype)


def _reference_gelu_and_mul(x):
    d = x.shape[-1] // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    return (torch.nn.functional.gelu(gate, approximate="none") * up).to(x.dtype)


def _reference_gelu_tanh_and_mul(x):
    d = x.shape[-1] // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    return (torch.nn.functional.gelu(gate, approximate="tanh") * up).to(x.dtype)


def _reference_swigluoai_and_mul(x, alpha, limit):
    d = x.shape[-1] // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    act = gate * torch.sigmoid(alpha * gate)
    return (act * (up + 1.0)).to(x.dtype)


def _reference_swiglu_clamp_and_mul(x, alpha, limit):
    d = x.shape[-1] // 2
    gate, up = x[..., :d].float(), x[..., d:].float()
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    act = gate * torch.sigmoid(alpha * gate)
    return (act * up).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_silu_and_mul_matches_reference_on_xpu(dtype: torch.dtype) -> None:
    from freetoken.kernel.triton.activation import silu_and_mul

    torch.manual_seed(0)
    x = torch.randn(17, 512, device="xpu", dtype=dtype) * 3  # 17: odd row count, no clean tiling
    out = silu_and_mul(x)
    expected = _reference_silu_and_mul(x)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


def test_gelu_and_mul_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.activation import gelu_and_mul

    torch.manual_seed(1)
    x = torch.randn(8, 256, device="xpu", dtype=torch.float16) * 3
    out = gelu_and_mul(x)
    expected = _reference_gelu_and_mul(x)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


def test_gelu_tanh_and_mul_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.activation import gelu_tanh_and_mul

    torch.manual_seed(2)
    x = torch.randn(8, 256, device="xpu", dtype=torch.float16) * 3
    out = gelu_tanh_and_mul(x)
    expected = _reference_gelu_tanh_and_mul(x)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


def test_swigluoai_and_mul_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.activation import swigluoai_and_mul

    torch.manual_seed(3)
    alpha, limit = 1.702, 7.0
    # deliberately wide range so clamping on both gate and up actually triggers
    x = torch.randn(8, 256, device="xpu", dtype=torch.float16) * 10
    out = swigluoai_and_mul(x, alpha=alpha, limit=limit)
    expected = _reference_swigluoai_and_mul(x, alpha, limit)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


def test_swiglu_clamp_and_mul_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.activation import swiglu_clamp_and_mul

    torch.manual_seed(4)
    alpha, limit = 1.0, 10.0
    x = torch.randn(8, 256, device="xpu", dtype=torch.float16) * 15
    out = swiglu_clamp_and_mul(x, alpha=alpha, limit=limit)
    expected = _reference_swiglu_clamp_and_mul(x, alpha, limit)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)


def test_out_parameter_is_written_in_place_on_xpu() -> None:
    """The out= path is a separate code branch (skips the torch.empty
    allocation) -- worth its own check, not just assuming it works because
    the allocate-fresh path does."""
    from freetoken.kernel.triton.activation import silu_and_mul

    torch.manual_seed(5)
    x = torch.randn(4, 128, device="xpu", dtype=torch.float16)
    out = torch.empty(4, 64, device="xpu", dtype=torch.float16)
    result = silu_and_mul(x, out=out)

    assert result.data_ptr() == out.data_ptr()
    expected = _reference_silu_and_mul(x)
    torch.testing.assert_close(out, expected, atol=3e-2, rtol=3e-2)
