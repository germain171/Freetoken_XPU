"""kernel/store.py's KV-cache-store fallback on Intel XPU (Milestone 3 of the
Intel-port effort). Same shape of bug as kernel/index.py: store_cache() always
used a tvm_ffi-JIT-compiled store.cu, unconditionally, no fallback -- this is
what mha_pool.py calls on every prefill/decode step to write new K/V rows into
the paged cache, so it blocked the second op of the first real forward pass.
Fixed with index_copy_, a native per-row scatter on every backend."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="needs Intel XPU",
)


def test_store_cache_matches_reference_on_xpu() -> None:
    from freetoken.kernel.store import store_cache

    torch.manual_seed(0)
    num_pages, num_heads, head_dim, n_new = 64, 4, 16, 11  # 11: odd, no clean tiling
    k_cache = torch.zeros(num_pages, num_heads, head_dim, device="xpu", dtype=torch.bfloat16)
    v_cache = torch.zeros(num_pages, num_heads, head_dim, device="xpu", dtype=torch.bfloat16)
    # unique, non-sorted slots -- exercises real scatter, not an identity copy
    indices = torch.randperm(num_pages, device="xpu")[:n_new].to(torch.int32)
    k = torch.randn(n_new, num_heads, head_dim, device="xpu", dtype=torch.bfloat16)
    v = torch.randn(n_new, num_heads, head_dim, device="xpu", dtype=torch.bfloat16)

    store_cache(k_cache, v_cache, indices, k, v)

    for i in range(n_new):
        slot = int(indices[i])
        torch.testing.assert_close(k_cache[slot], k[i])
        torch.testing.assert_close(v_cache[slot], v[i])
    # untouched slots must remain exactly zero
    touched = set(indices.tolist())
    for slot in range(num_pages):
        if slot not in touched:
            assert torch.all(k_cache[slot] == 0)
            assert torch.all(v_cache[slot] == 0)


def test_store_cache_casts_to_cache_dtype_on_xpu() -> None:
    """k/v arrive in compute dtype (often fp32 upstream of a bf16 cache); the
    fallback must cast, not silently reinterpret bytes the way a raw memcpy would."""
    from freetoken.kernel.store import store_cache

    torch.manual_seed(1)
    num_pages, dim, n_new = 8, 4, 3
    k_cache = torch.zeros(num_pages, dim, device="xpu", dtype=torch.bfloat16)
    v_cache = torch.zeros(num_pages, dim, device="xpu", dtype=torch.bfloat16)
    indices = torch.tensor([1, 3, 5], dtype=torch.int32, device="xpu")
    k = torch.randn(n_new, dim, device="xpu", dtype=torch.float32)
    v = torch.randn(n_new, dim, device="xpu", dtype=torch.float32)

    store_cache(k_cache, v_cache, indices, k, v)

    torch.testing.assert_close(k_cache[indices.long()], k.to(torch.bfloat16))
    torch.testing.assert_close(v_cache[indices.long()], v.to(torch.bfloat16))
