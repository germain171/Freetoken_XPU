"""kernel/triton/causal_conv1d_triton.py on Intel XPU (Milestone 2 of the
Intel-port effort).

The cleanest file checked so far: no PDL, no cooperative-grid launch, no raw
PTX (tl.exp2 is a portable Triton builtin, lowered per-backend -- the file's
own comment about it hitting CUDA's native ex2.approx SFU op is describing
what the CUDA backend does with it, not something the code depends on), and
no CUDA-only imports or device asserts at all. Went in expecting to find
something anyway, on the strength of norm.py and activation.py both looking
fine until actually checked -- this one held up: zero source changes needed,
these tests are the actual proof."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_causal_conv(
    x: torch.Tensor,  # (dim, total_tokens), this sequence's slice
    weight: torch.Tensor,  # (dim, width)
    left_context: torch.Tensor,  # (dim, width - 1), zeros if no initial state
    silu: bool,
) -> torch.Tensor:
    """Depthwise causal conv matching the kernel's own definition: out[:, t] =
    sum_j w[:, j] * padded[:, t + j], where padded = [left_context, x]."""
    width = weight.shape[1]
    padded = torch.cat([left_context, x], dim=1).float()
    dim, total = x.shape
    out = torch.zeros(dim, total, dtype=torch.float32, device=x.device)
    for j in range(width):
        out += weight[:, j : j + 1].float() * padded[:, j : j + total]
    if silu:
        out = out / (1.0 + torch.exp(-out))
    return out


def test_causal_conv1d_varlen_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_varlen

    torch.manual_seed(0)
    dim, width = 32, 4
    seq_lens = [17, 9]  # two varlen sequences, no clean tiling against BLOCK_M=16
    cu_seqlens = torch.tensor([0, seq_lens[0], sum(seq_lens)], dtype=torch.int32, device="xpu")
    total = sum(seq_lens)

    x = torch.randn(dim, total, device="xpu", dtype=torch.float32)
    weight = torch.randn(dim, width, device="xpu", dtype=torch.float32)
    num_slots = 2
    conv_states = torch.zeros(num_slots, dim, width - 1, device="xpu", dtype=torch.float32)
    cache_indices = torch.tensor([0, 1], dtype=torch.int32, device="xpu")
    has_initial_state = torch.zeros(2, dtype=torch.bool, device="xpu")  # both start cold: zero left-context

    out = causal_conv1d_varlen(
        x, weight, conv_states, cu_seqlens, cache_indices, has_initial_state, activation="silu"
    )

    start = 0
    for i, length in enumerate(seq_lens):
        seg = x[:, start : start + length]
        zeros_ctx = torch.zeros(dim, width - 1, device="xpu", dtype=torch.float32)
        expected = _reference_causal_conv(seg, weight, zeros_ctx, silu=True)
        torch.testing.assert_close(out[:, start : start + length], expected, atol=2e-3, rtol=2e-3)

        # conv_states tail must now hold this sequence's last (width-1) real tokens.
        expected_tail = seg[:, -(width - 1) :]
        torch.testing.assert_close(conv_states[cache_indices[i]], expected_tail, atol=1e-5, rtol=1e-5)
        start += length


def test_causal_conv1d_varlen_uses_initial_state_as_left_context_on_xpu() -> None:
    """A second chunk continuing from a real (non-zero) conv_state must read
    that state as left context, not implicitly zero-pad."""
    from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_varlen

    torch.manual_seed(1)
    dim, width = 16, 3
    length = 12
    cu_seqlens = torch.tensor([0, length], dtype=torch.int32, device="xpu")

    x = torch.randn(dim, length, device="xpu", dtype=torch.float32)
    weight = torch.randn(dim, width, device="xpu", dtype=torch.float32)
    initial_state = torch.randn(dim, width - 1, device="xpu", dtype=torch.float32)
    conv_states = initial_state.clone().unsqueeze(0)  # [1, dim, width-1]
    cache_indices = torch.tensor([0], dtype=torch.int32, device="xpu")
    has_initial_state = torch.ones(1, dtype=torch.bool, device="xpu")

    out = causal_conv1d_varlen(
        x, weight, conv_states, cu_seqlens, cache_indices, has_initial_state, activation="silu"
    )

    expected = _reference_causal_conv(x, weight, initial_state, silu=True)
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)


def test_causal_conv1d_decode_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_decode

    torch.manual_seed(2)
    batch, dim, width = 3, 24, 4
    state_len = width - 1

    x = torch.randn(batch, dim, device="xpu", dtype=torch.float32)
    weight = torch.randn(dim, width, device="xpu", dtype=torch.float32)
    conv_state = torch.randn(batch, dim, state_len, device="xpu", dtype=torch.float32)
    conv_state_indices = torch.arange(batch, dtype=torch.int32, device="xpu")

    expected_out = torch.empty(batch, dim, device="xpu", dtype=torch.float32)
    expected_new_state = torch.empty_like(conv_state)
    for b in range(batch):
        window = torch.cat([conv_state[b], x[b : b + 1].T], dim=1)  # (dim, width)
        acc = (window * weight).sum(dim=1)
        expected_out[b] = acc / (1.0 + torch.exp(-acc))
        expected_new_state[b] = window[:, 1:]  # shift left by one, drop oldest

    out = causal_conv1d_decode(x, conv_state, weight, conv_state_indices, activation="silu")

    torch.testing.assert_close(out, expected_out, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(conv_state, expected_new_state, atol=1e-5, rtol=1e-5)
