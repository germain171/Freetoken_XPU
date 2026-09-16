"""kernel/triton/sampling.py's fused top-k/top-p kernels on Intel XPU
(Milestone 2 of the Intel-port effort).

This is the file's real risk surface: _topk_fused/_topp_fused are cooperative-
grid, multi-CTA kernels (a per-row spin barrier via tl.atomic_add, four rounds
of tl.histogram-free bit-bracketing via tl.atomic_add into a shared per-row
histogram, then a masked tl.load(..., cache_modifier=".cg")). Three things
here are worth checking directly rather than assuming safe by analogy with
already-verified files:

  1. launch_cooperative_grid=True actually works end to end on this backend
     for THIS kernel shape (Milestone 0 proved cooperative launch doesn't
     deadlock in general, on a toy kernel -- not that this specific 80-reg,
     4-round-barrier kernel schedules co-resident CTAs correctly).
  2. cache_modifier=".cg" on tl.load is accepted by the Intel backend (per
     intel/intel-xpu-backend-for-triton#6715/#7948, ".cg" cache-hint loads
     are supported and used for bandwidth on PVC-class hardware -- but that's
     a different SKU than the Arc B60 this repo targets, so still worth a
     real run rather than trusting the issue tracker alone).
  3. tl.histogram is used again here (_bits_round), in the same file family
     where kernel/triton/moe_align.py had a real, silent-wrong-output bug on
     this backend (a histogram-output-derived mask on tl.atomic_add zeroed
     the result). The usage here is different -- the atomic_add here is
     unconditional (`tl.atomic_add(hist_ptr + jj, acc)`, no mask argument at
     all) -- but "structurally different from the known-bad pattern" is an
     argument for testing, not a substitute for it.

Both G == 1 (single CTA per row, no cooperative launch, no barrier) and G > 1
(genuine multi-CTA cooperative launch) are exercised explicitly: shape choice
controls this via _fused_plan's own logic (small V forces G == 1; large V
with small B forces G > 1 given a real GPU's subslice/SM count)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)

# V chosen so cdiv(V, 4096) == 1 -> _fused_plan's g_by_chunk == 1 -> G == 1
# regardless of the device's SM/subslice count.
_SMALL_V = 3000
# V chosen so cdiv(V, 4096) is comfortably > 1 even against a many-SM device,
# with B == 1 so g_by_sm is also large -> G > 1 (real cooperative launch).
_LARGE_V = 40000


def _softmax_probs(B, V, seed, scale=4.0):
    torch.manual_seed(seed)
    logits = torch.randn(B, V, device="xpu", dtype=torch.float32) * scale
    return torch.softmax(logits, dim=-1)


def _topk_threshold_and_mask(probs, k):
    """The kernel keeps every boundary tie, so the reference threshold is the
    k-th largest value per row and the mask is probs >= threshold (which may
    keep more than k elements when there are ties at the boundary)."""
    kth = probs.float().sort(dim=-1, descending=True).values[:, k - 1]
    mask = probs >= kth[:, None]
    return kth, mask


def _topp_threshold_and_mask(probs, p):
    sorted_vals, sorted_idx = probs.float().sort(dim=-1, descending=True)
    cum = sorted_vals.cumsum(dim=-1)
    B, V = probs.shape
    # first position where cumulative mass reaches p; clamp so p ~= 1 (fp
    # rounding may leave every row's cumsum just short) still selects the
    # last column instead of overflowing.
    reaches = cum >= (p[:, None] - 1e-6)
    first_idx = torch.where(reaches, torch.arange(V, device=probs.device).expand(B, V), V)
    first_idx = first_idx.min(dim=-1).values.clamp(max=V - 1)
    thr = sorted_vals.gather(1, first_idx[:, None]).squeeze(1)
    mask = probs >= thr[:, None]
    return thr, mask


@pytest.mark.parametrize("V", [_SMALL_V, _LARGE_V], ids=["single_cta", "cooperative"])
@pytest.mark.parametrize("k", [1, 5])
def test_top_k_renorm_matches_reference_on_xpu(V: int, k: int) -> None:
    from freetoken.kernel.triton.sampling import top_k_renorm_probs

    B = 1 if V == _LARGE_V else 6
    probs = _softmax_probs(B, V, seed=k * 100 + V)

    out = top_k_renorm_probs(probs, k)

    _, mask = _topk_threshold_and_mask(probs, k)
    expected = torch.where(mask, probs, torch.zeros_like(probs))
    expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
    # every kept row must sum back to 1 (renormalized), not just be masked
    torch.testing.assert_close(out.sum(dim=-1), torch.ones(B, device=out.device), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("V", [_SMALL_V, _LARGE_V], ids=["single_cta", "cooperative"])
def test_top_p_renorm_matches_reference_on_xpu(V: int) -> None:
    from freetoken.kernel.triton.sampling import top_p_renorm_probs

    B = 1 if V == _LARGE_V else 6
    probs = _softmax_probs(B, V, seed=7 + V)
    p = torch.full((B,), 0.9, device="xpu", dtype=torch.float32)

    out = top_p_renorm_probs(probs, p)

    _, mask = _topp_threshold_and_mask(probs, p)
    expected = torch.where(mask, probs, torch.zeros_like(probs))
    expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("V", [_SMALL_V, _LARGE_V], ids=["single_cta", "cooperative"])
def test_top_k_sampling_draws_from_the_kept_set_on_xpu(V: int) -> None:
    """The inverse-CDF draw is randomized, so this checks the structural
    guarantee (drawn token's prob is in the exact top-k-with-ties set) and
    determinism under a fixed seed, rather than an exact index match."""
    from freetoken.kernel.triton.sampling import top_k_sampling_from_probs

    B = 1 if V == _LARGE_V else 6
    k = 4
    probs = _softmax_probs(B, V, seed=11 + V)
    kth, _ = _topk_threshold_and_mask(probs, k)

    out1 = top_k_sampling_from_probs(probs, k, seed=42, offset=0)
    out2 = top_k_sampling_from_probs(probs, k, seed=42, offset=0)
    torch.testing.assert_close(out1, out2)

    drawn_probs = probs.gather(1, out1.long()[:, None]).squeeze(1)
    assert torch.all(drawn_probs >= kth - 1e-6)


@pytest.mark.parametrize("V", [_SMALL_V, _LARGE_V], ids=["single_cta", "cooperative"])
def test_top_p_sampling_draws_from_the_nucleus_on_xpu(V: int) -> None:
    from freetoken.kernel.triton.sampling import top_p_sampling_from_probs

    B = 1 if V == _LARGE_V else 6
    probs = _softmax_probs(B, V, seed=13 + V)
    p = torch.full((B,), 0.9, device="xpu", dtype=torch.float32)
    thr, _ = _topp_threshold_and_mask(probs, p)

    out1 = top_p_sampling_from_probs(probs, p, seed=7, offset=0)
    out2 = top_p_sampling_from_probs(probs, p, seed=7, offset=0)
    torch.testing.assert_close(out1, out2)

    drawn_probs = probs.gather(1, out1.long()[:, None]).squeeze(1)
    assert torch.all(drawn_probs >= thr - 1e-6)


@pytest.mark.parametrize("V", [_SMALL_V, _LARGE_V], ids=["single_cta", "cooperative"])
def test_top_k_top_p_combined_sampling_on_xpu(V: int) -> None:
    """TOPK=1 path in _topp_fused: the top-k stage's threshold becomes the
    top-p bracket's lower edge and the p target is scaled by the kept top-k
    mass -- a genuinely different code path from plain top-p (TOPK=0)."""
    from freetoken.kernel.triton.sampling import top_k_top_p_sampling_from_probs

    B = 1 if V == _LARGE_V else 6
    k = 8
    probs = _softmax_probs(B, V, seed=17 + V)
    p = torch.full((B,), 0.9, device="xpu", dtype=torch.float32)
    kth, topk_mask = _topk_threshold_and_mask(probs, k)

    out1 = top_k_top_p_sampling_from_probs(probs, k, p, seed=99, offset=0)
    out2 = top_k_top_p_sampling_from_probs(probs, k, p, seed=99, offset=0)
    torch.testing.assert_close(out1, out2)

    # the combined nucleus is a subset of the top-k set: whatever token is
    # drawn must at least clear the top-k threshold.
    drawn_probs = probs.gather(1, out1.long()[:, None]).squeeze(1)
    assert torch.all(drawn_probs >= kth - 1e-6)
    row_idx = torch.arange(B, device=probs.device)
    assert torch.all(topk_mask[row_idx, out1.long()])


def test_top_k_renorm_falls_back_to_single_cta_when_forced_on_xpu() -> None:
    """force_single=True is the cooperative-launch-unavailable fallback path
    (_exact_launch retries here after a RuntimeError) -- exercised directly
    since triggering the real RuntimeError path isn't reproducible on demand."""
    from freetoken.kernel.triton.sampling import _fused_launch, _topk_fused, _topk_target

    B, V, k = 1, _LARGE_V, 4
    probs = _softmax_probs(B, V, seed=23)
    target = _topk_target(k, B, probs.device)

    out = _fused_launch(probs, _topk_fused, target, None, False, None, None, force_single=True)

    _, mask = _topk_threshold_and_mask(probs, k)
    expected = torch.where(mask, probs, torch.zeros_like(probs))
    expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
