"""kernel/triton/attention.py's paged_attention() on Intel XPU (Milestone 2
of the Intel-port effort).

This file's blockers were just is_cuda asserts (relaxed the same way as
rope.py/causal_conv1d) and one torch.cuda.get_device_properties call
(_optin_smem_bytes) whose own calling code already treats "unknown" as 0
and picks conservative tile sizes -- so returning 0 off CUDA instead of
crashing needed no new logic, just not calling into torch.cuda at all.

One real reason for caution carried in from moe_align.py: _paged_attention_kernel
uses `for start in range(0, kv_len, BLOCK_N)` where kv_len is a genuinely
runtime, data-dependent value (loaded from indptr) -- the same *category*
of data-dependent-trip-count loop that moe_align.py's still-unexplained bug
involved (there via tl.range, here via plain range() inside @triton.jit).
Tested it for exactly that reason rather than assuming "looks fine" -- see
results below."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_paged_attention(
    q, k_cache, v_cache, indptr, indices, q_to_req, q_positions, sm_scale,
    sliding_window=None, sinks=None,
):
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.zeros_like(q, dtype=torch.float32)

    for t in range(num_tokens):
        req = int(q_to_req[t])
        kv_start, kv_end = int(indptr[req]), int(indptr[req + 1])
        kv_len = kv_end - kv_start
        qpos = int(q_positions[t])
        slots = indices[kv_start:kv_end]
        k_pos = torch.arange(kv_len, device=q.device)
        causal = k_pos <= qpos
        if sliding_window is not None and sliding_window > 0:
            causal = causal & ((k_pos + sliding_window) > qpos)

        for h in range(num_q_heads):
            kvh = h // group
            k = k_cache[slots, kvh, :].float()
            v = v_cache[slots, kvh, :].float()
            qv = q[t, h, :].float()
            scores = (qv[None, :] * k).sum(-1) * sm_scale
            scores = scores.masked_fill(~causal, float("-inf"))

            if sinks is not None:
                sink_logit = sinks[h].float()
                m = torch.maximum(scores.max(), sink_logit)
                exp_scores = torch.where(causal, torch.exp(scores - m), torch.zeros_like(scores))
                denom = exp_scores.sum() + torch.exp(sink_logit - m)
                out[t, h, :] = (exp_scores[:, None] * v).sum(0) / denom
            elif causal.any():
                p = torch.softmax(scores, dim=0)
                out[t, h, :] = (p[:, None] * v).sum(0)
            # else: no valid key at all and no sink -> output stays 0, matching
            # the kernel's `l_i == 0.0 -> 0.0` branch.

    return out.to(q.dtype)


def _make_paged_inputs(num_tokens, num_q_heads, num_kv_heads, head_dim, seq_lens, num_slots, seed):
    torch.manual_seed(seed)
    q = torch.randn(num_tokens, num_q_heads, head_dim, device="xpu", dtype=torch.float32)
    k_cache = torch.randn(num_slots, num_kv_heads, head_dim, device="xpu", dtype=torch.float32)
    v_cache = torch.randn(num_slots, num_kv_heads, head_dim, device="xpu", dtype=torch.float32)

    indptr = torch.tensor([0] + list(torch.tensor(seq_lens).cumsum(0).tolist()), dtype=torch.int32, device="xpu")
    total_kv = indptr[-1].item()
    # A real permutation, not identity, so this genuinely exercises the paging
    # indirection rather than accidentally matching a linear layout.
    indices = torch.randperm(num_slots, device="xpu")[:total_kv].to(torch.int32)

    q_to_req = torch.cat([torch.full((n,), i, dtype=torch.int64) for i, n in enumerate(seq_lens)]).to("xpu")
    q_positions = torch.cat([torch.arange(n, dtype=torch.int64) for n in seq_lens]).to("xpu")
    return q, k_cache, v_cache, indptr, indices, q_to_req, q_positions


def test_paged_attention_causal_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import paged_attention

    seq_lens = [5, 3]  # two requests -> exercises the paging/indptr logic for real
    num_q_heads, num_kv_heads, head_dim = 4, 2, 32  # GROUP=2, a real GQA case
    q, k_cache, v_cache, indptr, indices, q_to_req, q_positions = _make_paged_inputs(
        sum(seq_lens), num_q_heads, num_kv_heads, head_dim, seq_lens, num_slots=16, seed=0
    )
    sm_scale = head_dim**-0.5

    out = paged_attention(q, k_cache, v_cache, indptr, indices, q_to_req, q_positions, sm_scale)
    expected = _reference_paged_attention(
        q, k_cache, v_cache, indptr, indices, q_to_req, q_positions, sm_scale
    )
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)


def test_paged_attention_sliding_window_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import paged_attention

    seq_lens = [10]
    num_q_heads, num_kv_heads, head_dim = 2, 1, 32
    q, k_cache, v_cache, indptr, indices, q_to_req, q_positions = _make_paged_inputs(
        sum(seq_lens), num_q_heads, num_kv_heads, head_dim, seq_lens, num_slots=10, seed=1
    )
    sm_scale = head_dim**-0.5
    sliding_window = 4  # < seq_len, so this genuinely restricts the causal window

    out = paged_attention(
        q, k_cache, v_cache, indptr, indices, q_to_req, q_positions, sm_scale,
        sliding_window=sliding_window,
    )
    expected = _reference_paged_attention(
        q, k_cache, v_cache, indptr, indices, q_to_req, q_positions, sm_scale,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)


def test_paged_attention_with_sinks_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import paged_attention

    seq_lens = [6, 4]
    num_q_heads, num_kv_heads, head_dim = 4, 2, 32
    q, k_cache, v_cache, indptr, indices, q_to_req, q_positions = _make_paged_inputs(
        sum(seq_lens), num_q_heads, num_kv_heads, head_dim, seq_lens, num_slots=12, seed=2
    )
    sm_scale = head_dim**-0.5
    sinks = torch.randn(num_q_heads, device="xpu", dtype=torch.float32)

    out = paged_attention(q, k_cache, v_cache, indptr, indices, q_to_req, q_positions, sm_scale, sinks=sinks)
    expected = _reference_paged_attention(
        q, k_cache, v_cache, indptr, indices, q_to_req, q_positions, sm_scale, sinks=sinks
    )
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)
