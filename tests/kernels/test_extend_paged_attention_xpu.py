"""kernel/triton/attention.py's extend_paged_attention() on Intel XPU
(Milestone 2 of the Intel-port effort) -- the last of the file's three
entry points, and the one that actually exercises _select_extend_tile /
_optin_smem_bytes (the shared-memory-budget fix), since those feed
directly into this function's tile-size choice.

Covers the primary path only (_extend_attention_kernel, no separate
k_extend/v_extend tensors -- the common case where the new tokens' K/V are
already written into the paged cache before this call). NOT covered here:
the k_extend/v_extend split-kernel variant, and block_ends (multimodal
span forward-attention) -- both got the same is_cuda -> is_cpu guard fix,
but are unverified; see docs/intel-port/README.md."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_extend_attention(
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens, sm_scale,
    sliding_window=None, sinks=None,
):
    num_q_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.zeros(num_q_tokens, num_q_heads, head_dim, dtype=torch.float32, device=q.device)

    num_reqs = qo_indptr.numel() - 1
    for r in range(num_reqs):
        q_start, q_end = int(qo_indptr[r]), int(qo_indptr[r + 1])
        kv_start, kv_end = int(kv_indptr[r]), int(kv_indptr[r + 1])
        kv_len = kv_end - kv_start
        prefix_len = int(prefix_lens[r])
        slots = kv_indices[kv_start:kv_end]
        k_pos = torch.arange(kv_len, device=q.device)

        for local_m in range(q_end - q_start):
            tok = q_start + local_m
            q_abs_pos = prefix_len + local_m
            causal = k_pos <= q_abs_pos
            if sliding_window is not None and sliding_window > 0:
                causal = causal & ((k_pos + sliding_window) > q_abs_pos)

            for h in range(num_q_heads):
                kvh = h // group
                k = k_cache[slots, kvh, :].float()
                v = v_cache[slots, kvh, :].float()
                qv = q[tok, h, :].float()
                scores = (qv[None, :] * k).sum(-1) * sm_scale
                scores = scores.masked_fill(~causal, float("-inf"))

                if sinks is not None:
                    sink_logit = sinks[h].float()
                    m = torch.maximum(scores.max(), sink_logit)
                    exp_scores = torch.where(causal, torch.exp(scores - m), torch.zeros_like(scores))
                    denom = exp_scores.sum() + torch.exp(sink_logit - m)
                    out[tok, h, :] = (exp_scores[:, None] * v).sum(0) / denom
                elif causal.any():
                    p = torch.softmax(scores, dim=0)
                    out[tok, h, :] = (p[:, None] * v).sum(0)

    return out.to(q.dtype)


def _make_extend_inputs(q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots, seed):
    torch.manual_seed(seed)
    num_reqs = len(q_lens)
    num_q_tokens = sum(q_lens)
    kv_lens = [p + n for p, n in zip(prefix_lens, q_lens)]  # prefix + these new tokens, already cached

    q = torch.randn(num_q_tokens, num_q_heads, head_dim, device="xpu", dtype=torch.float16)
    k_cache = torch.randn(num_slots, num_kv_heads, head_dim, device="xpu", dtype=torch.float16)
    v_cache = torch.randn(num_slots, num_kv_heads, head_dim, device="xpu", dtype=torch.float16)

    qo_indptr = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int32, device="xpu")
    kv_indptr = torch.tensor([0] + list(torch.tensor(kv_lens).cumsum(0).tolist()), dtype=torch.int32, device="xpu")
    total_kv = kv_indptr[-1].item()
    kv_indices = torch.randperm(num_slots, device="xpu")[:total_kv].to(torch.int32)
    prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int32, device="xpu")

    return q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, num_reqs


def test_extend_from_nonzero_prefix_matches_reference_on_xpu() -> None:
    """The realistic continuation case: each request already has cached
    context (prefix_lens > 0) and is extending it with new tokens."""
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [4, 6]
    prefix_lens = [10, 3]  # nonzero -- exercises q_abs_pos = prefix_len + local offset
    num_q_heads, num_kv_heads, head_dim = 4, 2, 32  # GROUP=2
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, num_reqs = _make_extend_inputs(
        q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=40, seed=0
    )
    sm_scale = head_dim**-0.5
    max_q_len = max(q_lens)

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, max_q_len, sm_scale
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_extend_cold_start_matches_reference_on_xpu() -> None:
    """prefix_lens == 0: plain causal prefill from scratch, no continuation."""
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [8]
    prefix_lens = [0]
    num_q_heads, num_kv_heads, head_dim = 2, 1, 32
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, num_reqs = _make_extend_inputs(
        q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=10, seed=1
    )
    sm_scale = head_dim**-0.5

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, max(q_lens), sm_scale
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_extend_sliding_window_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [12]
    prefix_lens = [8]
    sliding_window = 5
    num_q_heads, num_kv_heads, head_dim = 2, 2, 32
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, num_reqs = _make_extend_inputs(
        q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=25, seed=2
    )
    sm_scale = head_dim**-0.5

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, max(q_lens), sm_scale,
        sliding_window=sliding_window,
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_extend_with_sinks_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [6, 5]
    prefix_lens = [4, 0]
    num_q_heads, num_kv_heads, head_dim = 4, 2, 32
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, num_reqs = _make_extend_inputs(
        q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=30, seed=3
    )
    sm_scale = head_dim**-0.5
    sinks = torch.randn(num_q_heads, device="xpu", dtype=torch.float32)

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, max(q_lens), sm_scale,
        sinks=sinks,
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale, sinks=sinks
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)
