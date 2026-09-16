import sys

sys.path.insert(0, r"F:\FreeToken\python")

import torch
import triton
import triton.language as tl

HIST = 16
EFFECTIVE_E = 8


@triton.jit
def probe_h_roundtrip_nblk_only(
    topk_ids_ptr, out_ptr, scratch_nblk, N_PAD: tl.constexpr, HIST: tl.constexpr,
    EFFECTIVE_E: tl.constexpr, block_size: tl.constexpr,
):
    tn = tl.arange(0, N_PAD)
    e = tl.load(topk_ids_ptr + tn)
    counts = tl.histogram(e, HIST)
    le = tl.arange(0, HIST)
    m_e = le < EFFECTIVE_E
    cnt = tl.where(m_e, counts, 0)
    nblk = (cnt + block_size - 1) // block_size
    excl_blk = tl.cumsum(nblk, 0) - nblk  # left in registers, NOT round-tripped

    tl.store(scratch_nblk + le, nblk, mask=m_e)
    tl.debug_barrier()
    nblk2 = tl.load(scratch_nblk + le, mask=m_e, other=0)

    for j in tl.range(0, tl.max(nblk2, 0)):
        tl.store(out_ptr + excl_blk + j, le, mask=m_e & (j < nblk2))


@triton.jit
def probe_i_roundtrip_excl_only(
    topk_ids_ptr, out_ptr, scratch_excl, N_PAD: tl.constexpr, HIST: tl.constexpr,
    EFFECTIVE_E: tl.constexpr, block_size: tl.constexpr,
):
    tn = tl.arange(0, N_PAD)
    e = tl.load(topk_ids_ptr + tn)
    counts = tl.histogram(e, HIST)
    le = tl.arange(0, HIST)
    m_e = le < EFFECTIVE_E
    cnt = tl.where(m_e, counts, 0)
    nblk = (cnt + block_size - 1) // block_size  # left in registers, NOT round-tripped
    excl_blk = tl.cumsum(nblk, 0) - nblk

    tl.store(scratch_excl + le, excl_blk, mask=m_e)
    tl.debug_barrier()
    excl2 = tl.load(scratch_excl + le, mask=m_e, other=0)

    for j in tl.range(0, tl.max(nblk, 0)):
        tl.store(out_ptr + excl2 + j, le, mask=m_e & (j < nblk))


def run(name, kernel, topk_ids, N_PAD, block_size, out_size=32):
    out = torch.full((out_size,), -1, dtype=torch.int32, device="xpu")
    scratch = torch.zeros((HIST,), dtype=torch.int32, device="xpu")
    kernel[(1,)](topk_ids, out, scratch, N_PAD=N_PAD, HIST=HIST, EFFECTIVE_E=EFFECTIVE_E, block_size=block_size)
    print(f"{name}: {out.tolist()}")


torch.manual_seed(0)
num_experts, block_size, numel = 8, 16, 200
topk_ids = torch.randint(0, num_experts, (numel,), dtype=torch.int32, device="xpu")
N_PAD = triton.next_power_of_2(numel)
padded = torch.full((N_PAD,), num_experts, dtype=torch.int32, device="xpu")
padded[:numel] = topk_ids

print("expected: [0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7]")
run("H (roundtrip nblk only, excl_blk stays in registers)", probe_h_roundtrip_nblk_only, padded, N_PAD, block_size)
run("I (roundtrip excl_blk only, nblk stays in registers)", probe_i_roundtrip_excl_only, padded, N_PAD, block_size)
