"""kernel/triton/moe_align.py on Intel XPU (Milestone 2 of the Intel-port effort).

Looked like the cleanest candidate yet on inspection -- no PDL, no raw PTX,
no CUDA-only imports, no is_cuda assert anywhere, and the one
tl.debug_barrier() in _moe_align_small is intra-CTA only (grid size is
literally (1,)) -- but all three of these fail on real hardware with
silently wrong output, not a clean error. See docs/intel-port/README.md
for the full investigation (three isolation probes ruled out tl.histogram,
masked vector atomic_add, and multi-CTA atomic accumulation individually --
none of them alone reproduce it). xfail(strict=True) so this stays a
tracked, visible signal rather than a plain failure, and so it loudly
flags if the underlying bug ever gets fixed without this file being
updated to match."""

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        not (hasattr(torch, "xpu") and torch.xpu.is_available()),
        reason="needs Intel XPU",
    ),
    pytest.mark.xfail(
        reason="_fill_and_count produces an empty histogram on XPU; see docs/intel-port/README.md",
        strict=True,
    ),
]


def _reference_moe_align(topk_ids: torch.Tensor, block_size: int, num_experts: int):
    numel = topk_ids.numel()
    effective_e = num_experts + 1
    ids = topk_ids.tolist()

    counts = [0] * effective_e
    for e in ids:
        if 0 <= e < effective_e:
            counts[e] += 1

    cumsum = [0] * (effective_e + 1)
    for i in range(effective_e):
        nblk = (counts[i] + block_size - 1) // block_size
        cumsum[i + 1] = cumsum[i] + nblk * block_size
    num_tokens_post_pad = cumsum[effective_e]

    expert_ids = []
    for i in range(effective_e):
        nblk = (cumsum[i + 1] - cumsum[i]) // block_size
        expert_ids.extend([i] * nblk)

    # Per-expert token-index sets, since the kernel's within-expert scatter
    # order is explicitly nondeterministic (atomicAdd-ranked) -- only the set
    # of tokens landing in each expert's region, and the padding, are checked.
    expert_tokens = [set() for _ in range(effective_e)]
    for tok_idx, e in enumerate(ids):
        if 0 <= e < effective_e:
            expert_tokens[e].add(tok_idx)

    return cumsum, expert_ids, num_tokens_post_pad, expert_tokens, numel


def _check_against_reference(topk_ids, block_size, num_experts, sorted_token_ids, expert_ids, num_tokens_post_pad):
    cumsum, expected_expert_ids, expected_post_pad, expert_tokens, numel = _reference_moe_align(
        topk_ids, block_size, num_experts
    )

    assert int(num_tokens_post_pad.item()) == expected_post_pad
    assert expert_ids[: len(expected_expert_ids)].tolist() == expected_expert_ids

    sorted_list = sorted_token_ids.tolist()
    for e, expected_set in enumerate(expert_tokens):
        region = sorted_list[cumsum[e] : cumsum[e + 1]]
        real_tokens = {t for t in region if t != numel}  # numel is the padding sentinel
        assert real_tokens == expected_set, f"expert {e}: region mismatch"
        assert len(real_tokens) == len(expected_set), f"expert {e}: duplicate token in region"
        # every padding slot in this expert's region must be the sentinel
        assert all(t == numel for t in region if t not in expected_set)


def test_moe_align_small_path_matches_reference_on_xpu() -> None:
    """numel <= 1024 -> the single fused-CTA kernel."""
    from freetoken.kernel.triton.moe_align import moe_align_block_size

    torch.manual_seed(0)
    num_experts, block_size, numel = 8, 16, 200
    topk_ids = torch.randint(0, num_experts, (numel,), dtype=torch.int32, device="xpu")

    sorted_token_ids, expert_ids, num_tokens_post_pad = moe_align_block_size(topk_ids, block_size, num_experts)
    _check_against_reference(topk_ids, block_size, num_experts, sorted_token_ids, expert_ids, num_tokens_post_pad)


def test_moe_align_large_path_matches_reference_on_xpu() -> None:
    """numel > 1024 -> the four-kernel pipeline (fill_and_count / cumsum_experts
    / fill_expert_ids / scatter), a genuinely different code path."""
    from freetoken.kernel.triton.moe_align import moe_align_block_size

    torch.manual_seed(1)
    num_experts, block_size, numel = 32, 64, 5000
    topk_ids = torch.randint(0, num_experts, (numel,), dtype=torch.int32, device="xpu")

    sorted_token_ids, expert_ids, num_tokens_post_pad = moe_align_block_size(topk_ids, block_size, num_experts)
    _check_against_reference(topk_ids, block_size, num_experts, sorted_token_ids, expert_ids, num_tokens_post_pad)


def test_moe_align_handles_uneven_expert_load_on_xpu() -> None:
    """Skewed routing (most tokens on a couple of experts, several experts
    empty) -- the padding/cumsum math is where an off-by-one would show up."""
    from freetoken.kernel.triton.moe_align import moe_align_block_size

    torch.manual_seed(2)
    num_experts, block_size, numel = 16, 32, 3000
    skewed = torch.cat([
        torch.zeros(numel - 100, dtype=torch.int32),
        torch.randint(1, num_experts, (100,), dtype=torch.int32),
    ])
    topk_ids = skewed[torch.randperm(numel)].to("xpu")

    sorted_token_ids, expert_ids, num_tokens_post_pad = moe_align_block_size(topk_ids, block_size, num_experts)
    _check_against_reference(topk_ids, block_size, num_experts, sorted_token_ids, expert_ids, num_tokens_post_pad)
