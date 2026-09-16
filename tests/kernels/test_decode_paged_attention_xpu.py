"""kernel/triton/attention.py's decode_paged_attention() on Intel XPU
(Milestone 2 of the Intel-port effort) -- the second of the two
attention.py entry points left untested when paged_attention was verified.

Same semantics as paged_attention (one query token per request, causal,
optional sliding window / sinks) but computed via a genuinely different
strategy worth testing in its own right: split-K across kv_splits, using
tl.dot (DPAS on Intel, per intel-xpu-backend-for-triton's own docs) for the
QK^T and PV matmuls in stage 1, then an online-softmax merge across splits
in stage 2. Reused the same reference math as test_paged_attention_xpu.py
(one query token per request here, rather than an arbitrary q_to_req)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_decode_attention(
    q, k_cache, v_cache, indptr, indices, q_positions, sm_scale,
    sliding_window=None, sinks=None,
):
    batch, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.zeros_like(q, dtype=torch.float32)

    for b in range(batch):
        kv_start, kv_end = int(indptr[b]), int(indptr[b + 1])
        kv_len = kv_end - kv_start
        qpos = int(q_positions[b])
        slots = indices[kv_start:kv_end]
        k_pos = torch.arange(kv_len, device=q.device)
        causal = k_pos <= qpos
        if sliding_window is not None and sliding_window > 0:
            causal = causal & ((k_pos + sliding_window) > qpos)

        for h in range(num_q_heads):
            kvh = h // group
            k = k_cache[slots, kvh, :].float()
            v = v_cache[slots, kvh, :].float()
            qv = q[b, h, :].float()
            scores = (qv[None, :] * k).sum(-1) * sm_scale
            scores = scores.masked_fill(~causal, float("-inf"))

            if sinks is not None:
                sink_logit = sinks[h].float()
                m = torch.maximum(scores.max(), sink_logit)
                exp_scores = torch.where(causal, torch.exp(scores - m), torch.zeros_like(scores))
                denom = exp_scores.sum() + torch.exp(sink_logit - m)
                out[b, h, :] = (exp_scores[:, None] * v).sum(0) / denom
            elif causal.any():
                p = torch.softmax(scores, dim=0)
                out[b, h, :] = (p[:, None] * v).sum(0)

    return out.to(q.dtype)


def _make_decode_inputs(batch, num_q_heads, num_kv_heads, head_dim, kv_lens, num_slots, max_kv_splits, num_kv_splits, seed):
    torch.manual_seed(seed)
    q = torch.randn(batch, num_q_heads, head_dim, device="xpu", dtype=torch.float16)
    k_cache = torch.randn(num_slots, num_kv_heads, head_dim, device="xpu", dtype=torch.float16)
    v_cache = torch.randn(num_slots, num_kv_heads, head_dim, device="xpu", dtype=torch.float16)

    indptr = torch.tensor([0] + list(torch.tensor(kv_lens).cumsum(0).tolist()), dtype=torch.int32, device="xpu")
    total_kv = indptr[-1].item()
    indices = torch.randperm(num_slots, device="xpu")[:total_kv].to(torch.int32)
    q_positions = torch.tensor([n - 1 for n in kv_lens], dtype=torch.int64, device="xpu")  # decode: attend to the whole cache

    attn_logits = torch.empty(batch, num_q_heads, max_kv_splits, head_dim, device="xpu", dtype=torch.float32)
    attn_lse = torch.empty(batch, num_q_heads, max_kv_splits, device="xpu", dtype=torch.float32)
    kv_splits = torch.full((batch,), num_kv_splits, dtype=torch.int32, device="xpu")

    return q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits


def test_decode_single_split_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import decode_paged_attention

    batch, num_q_heads, num_kv_heads, head_dim = 3, 8, 2, 64  # GROUP=4
    kv_lens = [12, 20, 7]
    q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits = _make_decode_inputs(
        batch, num_q_heads, num_kv_heads, head_dim, kv_lens, num_slots=40,
        max_kv_splits=1, num_kv_splits=1, seed=0,
    )
    sm_scale = head_dim**-0.5

    out = decode_paged_attention(
        q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits, 1, sm_scale
    )
    expected = _reference_decode_attention(q, k_cache, v_cache, indptr, indices, q_positions, sm_scale)
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_decode_multiple_splits_matches_reference_on_xpu() -> None:
    """kv_splits > 1 is the whole point of this kernel -- exercises the
    stage1/stage2 online-softmax merge, not just a single-split pass-through."""
    from freetoken.kernel.triton.attention import decode_paged_attention

    batch, num_q_heads, num_kv_heads, head_dim = 2, 4, 2, 64  # GROUP=2
    kv_lens = [128, 96]  # long enough for 4 real splits at MIN_BLOCK_KV granularity
    q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits = _make_decode_inputs(
        batch, num_q_heads, num_kv_heads, head_dim, kv_lens, num_slots=256,
        max_kv_splits=4, num_kv_splits=4, seed=1,
    )
    sm_scale = head_dim**-0.5

    out = decode_paged_attention(
        q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits, 4, sm_scale
    )
    expected = _reference_decode_attention(q, k_cache, v_cache, indptr, indices, q_positions, sm_scale)
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_decode_sliding_window_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import decode_paged_attention

    batch, num_q_heads, num_kv_heads, head_dim = 2, 4, 1, 64  # GROUP=4
    kv_lens = [50, 30]
    sliding_window = 16
    q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits = _make_decode_inputs(
        batch, num_q_heads, num_kv_heads, head_dim, kv_lens, num_slots=80,
        max_kv_splits=2, num_kv_splits=2, seed=2,
    )
    sm_scale = head_dim**-0.5

    out = decode_paged_attention(
        q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits, 2, sm_scale,
        sliding_window=sliding_window,
    )
    expected = _reference_decode_attention(
        q, k_cache, v_cache, indptr, indices, q_positions, sm_scale, sliding_window=sliding_window
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_decode_with_sinks_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import decode_paged_attention

    batch, num_q_heads, num_kv_heads, head_dim = 2, 4, 2, 64
    kv_lens = [40, 25]
    q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits = _make_decode_inputs(
        batch, num_q_heads, num_kv_heads, head_dim, kv_lens, num_slots=70,
        max_kv_splits=1, num_kv_splits=1, seed=3,
    )
    sm_scale = head_dim**-0.5
    sinks = torch.randn(num_q_heads, device="xpu", dtype=torch.float32)

    out = decode_paged_attention(
        q, k_cache, v_cache, indptr, indices, q_positions, attn_logits, attn_lse, kv_splits, 1, sm_scale,
        sinks=sinks,
    )
    expected = _reference_decode_attention(
        q, k_cache, v_cache, indptr, indices, q_positions, sm_scale, sinks=sinks
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)
