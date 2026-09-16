import sys

sys.path.insert(0, r"F:\FreeToken\python")

import torch
import triton
import triton.language as tl

HIST = 16
EFFECTIVE_E = 8


@triton.jit
def probe_e_dump_cnt_nblk_and_scalar_max(
    topk_ids_ptr, cnt_out, nblk_out, max_out, excl_out, N_PAD: tl.constexpr, HIST: tl.constexpr,
    EFFECTIVE_E: tl.constexpr, block_size: tl.constexpr,
):
    tn = tl.arange(0, N_PAD)
    e = tl.load(topk_ids_ptr + tn)
    counts = tl.histogram(e, HIST)
    le = tl.arange(0, HIST)
    m_e = le < EFFECTIVE_E
    cnt = tl.where(m_e, counts, 0)
    nblk = (cnt + block_size - 1) // block_size
    excl_blk = tl.cumsum(nblk, 0) - nblk
    tl.store(cnt_out + le, cnt)
    tl.store(nblk_out + le, nblk)
    tl.store(excl_out + le, excl_blk)
    m = tl.max(nblk, 0)
    tl.store(max_out, m)


torch.manual_seed(0)
num_experts, block_size, numel = 8, 16, 200
topk_ids = torch.randint(0, num_experts, (numel,), dtype=torch.int32, device="xpu")
N_PAD = triton.next_power_of_2(numel)
padded = torch.full((N_PAD,), num_experts, dtype=torch.int32, device="xpu")
padded[:numel] = topk_ids

cnt_out = torch.full((HIST,), -1, dtype=torch.int32, device="xpu")
nblk_out = torch.full((HIST,), -1, dtype=torch.int32, device="xpu")
excl_out = torch.full((HIST,), -1, dtype=torch.int32, device="xpu")
max_out = torch.full((1,), -1, dtype=torch.int32, device="xpu")

probe_e_dump_cnt_nblk_and_scalar_max[(1,)](
    padded, cnt_out, nblk_out, max_out, excl_out, N_PAD=N_PAD, HIST=HIST, EFFECTIVE_E=EFFECTIVE_E,
    block_size=block_size,
)
print("cnt:  ", cnt_out.tolist())
print("nblk: ", nblk_out.tolist())
print("excl: ", excl_out.tolist())
print("max(nblk,0) scalar:", max_out.tolist())

# reference
ids = topk_ids.tolist()
ref_counts = [0] * num_experts
for i in ids:
    ref_counts[i] += 1
print("ref cnt (expert 0..7):", ref_counts)
