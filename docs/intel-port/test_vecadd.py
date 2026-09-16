import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = out.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)
    return out

torch.manual_seed(0)
size = 98432
x = torch.rand(size, device='xpu')
y = torch.rand(size, device='xpu')

out_triton = add(x, y)
out_torch = x + y

max_diff = (out_triton - out_torch).abs().max().item()
print(f"Device: {x.device}")
print(f"Max difference vs torch native add: {max_diff}")
print("PASS" if max_diff < 1e-5 else "FAIL")
