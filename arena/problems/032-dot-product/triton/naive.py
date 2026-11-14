# This naive version is slower because it materialises every product in a
# scratch array and then reduces it: 8 extra bytes of DRAM traffic per element
# (write 4, read 4) instead of fusing the product into the reduction.
import torch
import triton
import triton.language as tl


@triton.jit
def product_kernel(a_ptr, b_ptr, tmp_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(a_ptr + idx.to(tl.int64), mask=mask)
    b = tl.load(b_ptr + idx.to(tl.int64), mask=mask)
    tl.store(tmp_ptr + idx.to(tl.int64), a * b, mask=mask)


@triton.jit
def sum_partial_kernel(tmp_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    acc = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = (idx < n) & (idx < start + CHUNK)
        v = tl.load(tmp_ptr + idx.to(tl.int64), mask=mask, other=0.0)
        acc += v
    tl.store(part_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def final_sum_kernel(part_ptr, out_ptr, np, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(part_ptr + offs, mask=offs < np, other=0.0)
    tl.store(out_ptr, tl.sum(v, axis=0))


def solve(A, B, output, N):
    BLOCK = 1024
    tmp = torch.empty_like(A)
    product_kernel[(triton.cdiv(N, BLOCK),)](A, B, tmp, N, BLOCK=BLOCK)
    np = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, np)
    partials = torch.empty((np,), device=A.device, dtype=torch.float32)
    sum_partial_kernel[(np,)](tmp, partials, N, CHUNK=chunk, BLOCK=BLOCK)
    final_sum_kernel[(1,)](partials, output, np, BLOCK=triton.next_power_of_2(np))
