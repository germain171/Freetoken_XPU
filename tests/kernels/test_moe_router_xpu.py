"""kernel/triton/moe_router.py on Intel XPU (Milestone 2 of the Intel-port effort).

Clean on inspection: no raw PTX, no atomics, no tl.histogram, no cooperative
launch, no is_cuda assert to relax. The one thing worth actually checking
rather than assuming safe by analogy: launch_pdl here is a genuine
declared tl.constexpr kernel parameter (unlike norm.py/activation.py's
bug), gating tl.extra.cuda.gdc_wait()/gdc_launch_dependents() -- calls
referenced via an attribute path rather than norm.py's plain top-level
import. Never actually true on XPU (gated by is_sm90_supported(), which
correctly returns False off CUDA), so this is a dead-branch question:
does Triton's constexpr dead-code elimination avoid ever touching
tl.extra.cuda on this backend. The test below is the actual proof, not
just the (correct, as it turns out) assumption."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_fused_topk_softmax(gating_output, topk, renormalize, num_token_non_padded=None):
    M, N = gating_output.shape
    probs = torch.softmax(gating_output.float(), dim=-1)
    # Ties broken toward the lowest expert id, matching the kernel's tl.min(lane_id)
    # rule -- torch.topk's own tie-breaking isn't documented/guaranteed to agree, so
    # this reference resolves ties explicitly rather than trusting topk() to match.
    values = torch.empty(M, topk, dtype=torch.float32, device=gating_output.device)
    indices = torch.empty(M, topk, dtype=torch.int32, device=gating_output.device)
    remaining = probs.clone()
    for k in range(topk):
        max_val = remaining.max(dim=-1, keepdim=True).values
        is_max = remaining == max_val
        # lowest index among ties
        idx = torch.where(is_max, torch.arange(N, device=probs.device).expand(M, N), N + 1).min(dim=-1).values
        values[:, k] = probs.gather(1, idx[:, None].long()).squeeze(1)
        indices[:, k] = idx.to(torch.int32)
        remaining.scatter_(1, idx[:, None].long(), float("-inf"))

    if renormalize:
        row_sum = values.sum(dim=-1, keepdim=True)
        values = values / torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))

    if num_token_non_padded is not None:
        limit = int(num_token_non_padded.item())
        row_idx = torch.arange(M, device=gating_output.device)[:, None]
        indices = torch.where(row_idx < limit, indices, torch.full_like(indices, -1))

    return values, indices


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("topk", [2, 4])
def test_fused_topk_softmax_matches_reference_on_xpu(topk: int, renormalize: bool) -> None:
    from freetoken.kernel.triton.moe_router import fused_topk_softmax

    torch.manual_seed(0)
    M, N = 37, 16  # 37: odd row count, no clean BLOCK_M tiling
    gating_output = torch.randn(M, N, device="xpu", dtype=torch.float32) * 4

    weights, indices = fused_topk_softmax(gating_output, topk, renormalize)
    expected_weights, expected_indices = _reference_fused_topk_softmax(gating_output, topk, renormalize)

    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights, atol=1e-4, rtol=1e-4)


def test_fused_topk_softmax_with_ties_matches_reference_on_xpu() -> None:
    """Rows with genuinely tied logits -- exercises the "lowest expert id
    wins" rule specifically, not just generic random data where ties are
    vanishingly unlikely to occur by chance."""
    from freetoken.kernel.triton.moe_router import fused_topk_softmax

    topk = 3
    gating_output = torch.tensor(
        [
            [5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 3-way tie for the top slots
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],  # all tied
        ],
        device="xpu",
        dtype=torch.float32,
    )

    weights, indices = fused_topk_softmax(gating_output, topk, renormalize=True)
    expected_weights, expected_indices = _reference_fused_topk_softmax(gating_output, topk, renormalize=True)

    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights, atol=1e-4, rtol=1e-4)


def test_fused_topk_softmax_token_limit_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.moe_router import fused_topk_softmax

    torch.manual_seed(1)
    M, N, topk = 20, 16, 2
    gating_output = torch.randn(M, N, device="xpu", dtype=torch.float32) * 3
    num_token_non_padded = torch.tensor(12, device="xpu", dtype=torch.int32)

    weights, indices = fused_topk_softmax(
        gating_output, topk, renormalize=True, num_token_non_padded=num_token_non_padded
    )
    expected_weights, expected_indices = _reference_fused_topk_softmax(
        gating_output, topk, renormalize=True, num_token_non_padded=num_token_non_padded
    )

    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights, atol=1e-4, rtol=1e-4)
