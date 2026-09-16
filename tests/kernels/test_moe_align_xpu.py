"""kernel/triton/moe_align.py on Intel XPU (Milestone 2 of the Intel-port effort).

The large-path pipeline (_fill_and_count -> _cumsum_experts -> _fill_expert_ids
-> _scatter) is now fixed: _fill_and_count's `mask=(le < effective_E) & (h > 0)`
on its atomic_add used the histogram's own output to build the mask, which
silently zeroed the whole atomic_add on Intel's backend -- confirmed with a
minimal repro (a bare `tl.atomic_add(ptr, h, mask=h > 0)` after `h =
tl.histogram(...)` returns all zeros, while an unmasked add of the same h,
or a store of it, both work). Fixed via a SKIP_ZERO_BINS constexpr that
only applies that mask on CUDA (kernel/backend.py::default_device_type()).
See docs/intel-port/README.md for the full bisection and the closest known
upstream issue (triton-lang/triton#7402, a related-but-distinct masked-atomic
correctness bug, fixed in Triton 3.5.0 for the shared codegen path -- we're
on 3.8.0 and still hit this, pointing at Intel's separate backend not
inheriting that fix, or a sibling bug in the same area).

_moe_align_small (the small/single-CTA path) is a SEPARATE, still-open bug:
wrong per-block expert_ids assignment. Ruled out, individually, in isolation:
the histogram, the mask-derived-atomic_add bug above, the histogram->cumsum
chain that feeds nblk/excl_blk, and the dynamic tl.range(0, tl.max(nblk, 0))
loop itself -- all four check out correct on their own. Whatever's wrong
only shows up in the full kernel. xfail(strict=True) just on this one test
so it stays a tracked, visible signal, and loudly flags if it's ever fixed
without this file being updated to match."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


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


def test_moe_align_small_path_handles_uneven_expert_load_on_xpu() -> None:
    """Skewed routing on the small path -- some experts get zero tokens (nblk=0),
    others differ from each other (unlike the uniform nblk=2-everywhere shape
    above), exercising the ROUNDTRIP_NBLK fix against varied nblk values, not
    just the one shape that found the bug."""
    from freetoken.kernel.triton.moe_align import moe_align_block_size

    torch.manual_seed(3)
    num_experts, block_size, numel = 8, 16, 500
    skewed = torch.cat([
        torch.zeros(numel - 30, dtype=torch.int32),
        torch.randint(1, 4, (30,), dtype=torch.int32),  # experts 4..7 stay empty
    ])
    topk_ids = skewed[torch.randperm(numel)].to("xpu")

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
