"""kernel/triton/fused_moe.py on Intel XPU (Milestone 2 of the Intel-port
effort), via its Python wrappers in kernel/moe_impl.py.

Clean on inspection -- the only hit for every known red flag from this
port (PDL, launch_pdl, cooperative launch, raw PTX, tl.histogram,
cache_modifier, CUDA-only torch calls) was a single tl.dot call, already
confirmed working via DPAS in test_decode_paged_attention_xpu.py. No
is_cuda assert anywhere in the call path exercised here.

Notably, moe_align_block_size_triton here is a COMPLETELY DIFFERENT
algorithm from kernel/triton/moe_align.py's moe_align_block_size (which
had the real, upstream-reportable tl.histogram+atomic_add bug) -- this one
is atomics-free: each grid program owns a private row of a per-pid-per-
expert counts table (no shared-write races to begin with), with a serial
prefix-sum stage instead of tl.histogram. Different implementation of the
same operation, tested separately rather than assumed safe by association
with either the fixed or the still-broken moe_align.py path."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def test_moe_align_block_size_triton_matches_reference_on_xpu() -> None:
    from freetoken.kernel.moe_impl import moe_align_block_size_triton

    torch.manual_seed(0)
    num_experts, block_size, numel = 8, 16, 200
    effective_e = num_experts + 1
    topk_ids = torch.randint(0, num_experts, (numel, 1), dtype=torch.int32, device="xpu")
    flat_ids = topk_ids.flatten()

    sorted_token_ids, expert_ids, num_tokens_post_pad = moe_align_block_size_triton(
        topk_ids, block_size, num_experts
    )

    counts = [0] * effective_e
    for e in flat_ids.tolist():
        counts[e] += 1
    cumsum = [0] * (effective_e + 1)
    for i in range(effective_e):
        nblk = (counts[i] + block_size - 1) // block_size
        cumsum[i + 1] = cumsum[i] + nblk * block_size
    expected_post_pad = cumsum[effective_e]
    expected_expert_ids = []
    for i in range(effective_e):
        nblk = (cumsum[i + 1] - cumsum[i]) // block_size
        expected_expert_ids.extend([i] * nblk)

    assert int(num_tokens_post_pad.item()) == expected_post_pad
    assert expert_ids[: len(expected_expert_ids)].tolist() == expected_expert_ids

    numel_flat = flat_ids.numel()
    sorted_list = sorted_token_ids.tolist()
    expert_tokens = [set() for _ in range(effective_e)]
    for tok_idx, e in enumerate(flat_ids.tolist()):
        expert_tokens[e].add(tok_idx)
    for e, expected_set in enumerate(expert_tokens):
        region = sorted_list[cumsum[e] : cumsum[e + 1]]
        real_tokens = {t for t in region if t != numel_flat}
        assert real_tokens == expected_set, f"expert {e}: region mismatch"


def test_moe_sum_reduce_matches_reference_on_xpu() -> None:
    from freetoken.kernel.moe_impl import moe_sum_reduce_triton

    torch.manual_seed(1)
    token_num, topk_num, hidden_dim = 13, 4, 256  # 13: odd, no clean BLOCK_M tiling
    inp = torch.randn(token_num, topk_num, hidden_dim, device="xpu", dtype=torch.float16)
    out = torch.empty(token_num, hidden_dim, device="xpu", dtype=torch.float16)

    moe_sum_reduce_triton(inp, out)
    expected = inp.float().sum(dim=1).to(inp.dtype)

    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


def _run_fused_moe_matmul(top_k: int, mul_routed_weight: bool):
    """Shared setup for the fused_moe_kernel_triton tests: real
    moe_align_block_size_triton output feeding a real fused_moe_kernel_triton
    call, mirroring moe/fused.py's fused_experts_impl exactly (cache shape,
    strides, top_k handling) rather than a simplified stand-in."""
    from freetoken.kernel.moe_impl import fused_moe_kernel_triton, moe_align_block_size_triton

    torch.manual_seed(2)
    num_tokens, K, num_experts, N = 11, 32, 4, 64
    block_size_m = 16

    A = torch.randn(num_tokens, K, device="xpu", dtype=torch.float16)
    B = torch.randn(num_experts, N, K, device="xpu", dtype=torch.float16)
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device="xpu")
    topk_weights = torch.rand(num_tokens, top_k, device="xpu", dtype=torch.float32)

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size_triton(
        topk_ids, block_size_m, num_experts
    )

    cache = torch.empty(num_tokens * top_k * N, device="xpu", dtype=torch.float16)
    C = cache.view(num_tokens, top_k, N)

    config = {"BLOCK_SIZE_M": block_size_m, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 1}
    fused_moe_kernel_triton(
        A, B, C, topk_weights, topk_ids, sorted_token_ids, expert_ids, num_tokens_post_padded,
        mul_routed_weight, top_k, config, compute_type=torch.float16,
    )

    # Reference: for each (token, k-th expert) pair, C[token, k] should be
    # A[token] @ B[topk_ids[token, k]].T, scaled by topk_weights if
    # mul_routed_weight, computed directly -- not via the kernel's own
    # sorted/padded intermediate representation.
    expected = torch.empty_like(C)
    for t in range(num_tokens):
        for k in range(top_k):
            e = int(topk_ids[t, k])
            val = (A[t].float() @ B[e].float().T)
            if mul_routed_weight:
                val = val * topk_weights[t, k]
            expected[t, k] = val.to(C.dtype)

    torch.testing.assert_close(C, expected, atol=3e-2, rtol=3e-2)


def test_fused_moe_kernel_matches_reference_top1_on_xpu() -> None:
    _run_fused_moe_matmul(top_k=1, mul_routed_weight=False)


def test_fused_moe_kernel_matches_reference_top2_with_routed_weight_on_xpu() -> None:
    _run_fused_moe_matmul(top_k=2, mul_routed_weight=True)
