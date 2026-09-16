"""kernel/triton/attention.py's extend_paged_attention() on Intel XPU
(Milestone 2/3 of the Intel-port effort) -- the last of the file's three
entry points, and the one that actually exercises _select_extend_tile /
_optin_smem_bytes (the shared-memory-budget fix), since those feed
directly into this function's tile-size choice.

Covers the primary path (_extend_attention_kernel, no separate
k_extend/v_extend tensors -- the common case where the new tokens' K/V are
already written into the paged cache before this call), the k_extend/v_extend
split-kernel variant (_extend_attention_split_kernel, used when the new
tokens' K/V haven't been written into the paged cache yet), and block_ends
(multimodal span forward-attention), on both kernels."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_extend_attention(
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens, sm_scale,
    sliding_window=None, sinks=None, block_ends=None,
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
            if block_ends is not None:
                # a token inside a multimodal span also attends forward to every key
                # before the span's end, in this request's own kv coordinate, not just
                # the keys causally before it.
                block_end = int(block_ends[tok])
                causal = causal | (k_pos < block_end)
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


def _make_split_inputs(q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots, seed):
    """Derives the k_extend/v_extend split-kernel's calling convention from the SAME
    underlying random data _make_extend_inputs builds for the primary path: the
    "already cached" combined kv_indices covers [0, prefix_len) then [prefix_len, kv_len)
    per request (see _make_extend_inputs), so slicing at prefix_len yields exactly what a
    real caller has BEFORE writing the new tokens into the paged cache -- kv_indptr/
    kv_indices covering only the prefix, and the new tokens' own K/V pulled out into
    k_extend/v_extend, indexed by absolute token position like a real caller would have
    them before the cache write."""
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, num_reqs = _make_extend_inputs(
        q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots, seed
    )
    kv_indptr_prefix = torch.tensor(
        [0] + list(torch.tensor(prefix_lens).cumsum(0).tolist()), dtype=torch.int32, device="xpu"
    )
    k_extend = torch.empty(q.shape[0], num_kv_heads, head_dim, device="xpu", dtype=q.dtype)
    v_extend = torch.empty(q.shape[0], num_kv_heads, head_dim, device="xpu", dtype=q.dtype)
    prefix_slot_parts = []
    for r in range(num_reqs):
        kv_start, kv_end = int(kv_indptr[r]), int(kv_indptr[r + 1])
        p = prefix_lens[r]
        slots = kv_indices[kv_start:kv_end]
        prefix_slot_parts.append(slots[:p])
        q_start = int(qo_indptr[r])
        q_len = q_lens[r]
        new_slots = slots[p:]
        k_extend[q_start:q_start + q_len] = k_cache[new_slots]
        v_extend[q_start:q_start + q_len] = v_cache[new_slots]
    kv_indices_prefix = (
        torch.cat(prefix_slot_parts) if prefix_slot_parts else torch.empty(0, dtype=torch.int32, device="xpu")
    )
    return (
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t,
        kv_indptr_prefix, kv_indices_prefix, k_extend, v_extend,
    )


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


def test_extend_split_kernel_matches_reference_on_xpu() -> None:
    """_extend_attention_split_kernel: the new tokens' K/V are supplied directly
    (k_extend/v_extend), not yet written into the paged cache -- a genuinely
    different code path from the primary kernel (two separate attention loops:
    prefix via k_cache/kv_indices, new tokens via k_extend/v_extend directly)."""
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [4, 6]
    prefix_lens = [10, 3]
    num_q_heads, num_kv_heads, head_dim = 4, 2, 32
    (
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t,
        kv_indptr_prefix, kv_indices_prefix, k_extend, v_extend,
    ) = _make_split_inputs(q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=40, seed=0)
    sm_scale = head_dim**-0.5

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr_prefix, kv_indices_prefix, prefix_lens_t,
        max(q_lens), sm_scale, k_extend=k_extend, v_extend=v_extend,
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_extend_split_kernel_cold_start_matches_reference_on_xpu() -> None:
    """prefix_len == 0 for every request: the split kernel's first loop
    (tl.range(0, prefix_len, BLOCK_N)) runs zero iterations, so this token
    comes entirely from k_extend/v_extend -- worth its own check, not just
    assuming the trivial-prefix-loop case degrades gracefully."""
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [7]
    prefix_lens = [0]
    num_q_heads, num_kv_heads, head_dim = 2, 1, 32
    (
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t,
        kv_indptr_prefix, kv_indices_prefix, k_extend, v_extend,
    ) = _make_split_inputs(q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=15, seed=1)
    sm_scale = head_dim**-0.5

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr_prefix, kv_indices_prefix, prefix_lens_t,
        max(q_lens), sm_scale, k_extend=k_extend, v_extend=v_extend,
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_extend_split_kernel_with_sliding_window_matches_reference_on_xpu() -> None:
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [12]
    prefix_lens = [8]
    sliding_window = 5
    num_q_heads, num_kv_heads, head_dim = 2, 2, 32
    (
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t,
        kv_indptr_prefix, kv_indices_prefix, k_extend, v_extend,
    ) = _make_split_inputs(q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=25, seed=2)
    sm_scale = head_dim**-0.5

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr_prefix, kv_indices_prefix, prefix_lens_t,
        max(q_lens), sm_scale, sliding_window=sliding_window, k_extend=k_extend, v_extend=v_extend,
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def _make_block_ends(qo_indptr, prefix_lens, span_start, span_len):
    """Every token's block_ends is 0 (no span) except a contiguous span of
    span_len tokens, in this request's own kv coordinate, starting at
    span_start (>= prefix_len, i.e. within the new tokens) -- every token in
    that span shares the same block_end (span_start + span_len), so each one
    also attends forward to the rest of the span, not just causally."""
    num_q_tokens = int(qo_indptr[-1])
    block_ends = torch.zeros(num_q_tokens, dtype=torch.int32, device="xpu")
    num_reqs = qo_indptr.numel() - 1
    for r in range(num_reqs):
        q_start, q_end = int(qo_indptr[r]), int(qo_indptr[r + 1])
        prefix_len = int(prefix_lens[r])
        for local_m in range(q_end - q_start):
            abs_pos = prefix_len + local_m
            if span_start <= abs_pos < span_start + span_len:
                block_ends[q_start + local_m] = span_start + span_len
    return block_ends


def test_extend_with_block_ends_matches_reference_on_xpu() -> None:
    """The primary kernel's HAS_BLOCKS path: rows inside a multimodal span
    also attend forward to the span's later keys, not just causally-prior
    ones -- a genuinely different masking rule from plain causal attention."""
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [10]
    prefix_lens = [4]
    num_q_heads, num_kv_heads, head_dim = 2, 2, 32
    q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, num_reqs = _make_extend_inputs(
        q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=20, seed=4
    )
    sm_scale = head_dim**-0.5
    # span sits inside the new tokens (positions 4..9 in kv coordinate); a 3-token span
    # starting at position 5 means tokens at kv positions 5,6,7 all see each other,
    # including position 7 -> 5 (a forward, non-causal look for the token at position 5).
    block_ends = _make_block_ends(qo_indptr, prefix_lens_t, span_start=5, span_len=3)

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, max(q_lens), sm_scale,
        block_ends=block_ends,
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale, block_ends=block_ends
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)


def test_extend_split_kernel_with_block_ends_matches_reference_on_xpu() -> None:
    """Both narrow features together: the split kernel's HAS_BLOCKS branch
    subtracts prefix_len to convert block_ends into the second loop's local
    coordinate (block_ends_ptr holds absolute/prefix-inclusive positions) --
    the one line that's genuinely specific to the split kernel's block_ends
    handling, not shared with the primary kernel's."""
    from freetoken.kernel.triton.attention import extend_paged_attention

    q_lens = [10]
    prefix_lens = [4]
    num_q_heads, num_kv_heads, head_dim = 2, 2, 32
    (
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t,
        kv_indptr_prefix, kv_indices_prefix, k_extend, v_extend,
    ) = _make_split_inputs(q_lens, prefix_lens, num_q_heads, num_kv_heads, head_dim, num_slots=20, seed=4)
    sm_scale = head_dim**-0.5
    block_ends = _make_block_ends(qo_indptr, prefix_lens_t, span_start=5, span_len=3)

    out = extend_paged_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr_prefix, kv_indices_prefix, prefix_lens_t, max(q_lens), sm_scale,
        k_extend=k_extend, v_extend=v_extend, block_ends=block_ends,
    )
    expected = _reference_extend_attention(
        q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, prefix_lens_t, sm_scale, block_ends=block_ends
    )
    torch.testing.assert_close(out, expected, atol=5e-2, rtol=5e-2)
