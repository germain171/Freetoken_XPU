"""kernel/triton/rope.py on Intel XPU (Milestone 2 of the Intel-port effort).

Unlike norm.py and activation.py, this file has no PDL scaffolding, no raw
PTX (tl.inline_asm_elementwise), and no libdevice calls -- just tl.load/
tl.store and plain arithmetic. The only blocker was two `assert x.is_cuda`
guards with no other CUDA dependency behind them; see docs/intel-port/README.md."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def _reference_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    nnz = query.shape[0]
    rotary_dim = cos_sin_cache.shape[1]
    half = rotary_dim // 2
    head_q = query.shape[1] // head_size
    head_k = key.shape[1] // head_size
    qv = query.view(nnz, head_q, head_size).clone().float()
    kv = key.view(nnz, head_k, head_size).clone().float()
    cos = cos_sin_cache[positions, :half].float().unsqueeze(1)  # (nnz, 1, half)
    sin = cos_sin_cache[positions, half:rotary_dim].float().unsqueeze(1)

    if is_neox:
        idx0 = torch.arange(0, half, device=query.device)
        idx1 = torch.arange(half, rotary_dim, device=query.device)
    else:
        idx0 = torch.arange(0, rotary_dim, 2, device=query.device)
        idx1 = torch.arange(1, rotary_dim, 2, device=query.device)

    for v in (qv, kv):
        x0, x1 = v[..., idx0].clone(), v[..., idx1].clone()
        v[..., idx0] = x0 * cos - x1 * sin
        v[..., idx1] = x1 * cos + x0 * sin

    return qv.to(query.dtype).view_as(query), kv.to(key.dtype).view_as(key)


@pytest.mark.parametrize("is_neox", [True, False])
def test_rope_matches_reference_on_xpu(is_neox: bool) -> None:
    from freetoken.kernel.triton.rope import apply_rope_with_cos_sin_cache_inplace

    torch.manual_seed(0)
    nnz, num_heads, head_size, max_pos = 13, 4, 64, 100
    rotary_dim = head_size

    positions = torch.randint(0, max_pos, (nnz,), device="xpu")
    query = torch.randn(nnz, num_heads * head_size, device="xpu", dtype=torch.float16)
    key = torch.randn(nnz, num_heads * head_size, device="xpu", dtype=torch.float16)
    cos_sin_cache = torch.randn(max_pos, rotary_dim, device="xpu", dtype=torch.float32)

    expected_q, expected_k = _reference_rope(positions, query, key, head_size, cos_sin_cache, is_neox)

    apply_rope_with_cos_sin_cache_inplace(positions, query, key, head_size, cos_sin_cache, is_neox=is_neox)

    torch.testing.assert_close(query, expected_q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(key, expected_k, atol=2e-2, rtol=2e-2)


def test_mrope_matches_torch_fallback_on_xpu() -> None:
    """Cross-checks the Triton kernel against this same file's own
    apply_mrope_torch_fallback, rather than a second hand-written reference."""
    from freetoken.kernel.triton.rope import (
        apply_mrope_torch_fallback,
        apply_mrope_with_cos_sin_cache_inplace,
    )

    torch.manual_seed(0)
    nnz, num_heads, head_size, max_pos = 11, 4, 64, 100
    rotary_dim = head_size
    half = rotary_dim // 2

    positions = torch.randint(0, max_pos, (3, nnz), device="xpu")
    section_table = torch.randint(0, 3, (half,), device="xpu")
    cos_sin_cache = torch.randn(max_pos, rotary_dim, device="xpu", dtype=torch.float32)

    query_kernel = torch.randn(nnz, num_heads * head_size, device="xpu", dtype=torch.float16)
    key_kernel = torch.randn(nnz, num_heads * head_size, device="xpu", dtype=torch.float16)
    query_ref, key_ref = query_kernel.clone(), key_kernel.clone()

    apply_mrope_with_cos_sin_cache_inplace(
        positions, query_kernel, key_kernel, head_size, cos_sin_cache, section_table
    )
    apply_mrope_torch_fallback(positions, query_ref, key_ref, head_size, cos_sin_cache, section_table)

    torch.testing.assert_close(query_kernel, query_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(key_kernel, key_ref, atol=2e-2, rtol=2e-2)
