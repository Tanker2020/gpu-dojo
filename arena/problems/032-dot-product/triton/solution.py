import triton
import triton.language as tl


@triton.jit
def dot_partial_kernel(a_ptr, b_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    acc = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = (idx < n) & (idx < start + CHUNK)
        a = tl.load(a_ptr + idx.to(tl.int64), mask=mask, other=0.0)
        b = tl.load(b_ptr + idx.to(tl.int64), mask=mask, other=0.0)
        acc += a * b
    tl.store(part_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def final_sum_kernel(part_ptr, out_ptr, np, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(part_ptr + offs, mask=offs < np, other=0.0)
    tl.store(out_ptr, tl.sum(vals, axis=0))


def solve(A, B, output, N):
    BLOCK = 1024
    np = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, np)
    import torch
    partials = torch.empty((np,), device=A.device, dtype=torch.float32)
    dot_partial_kernel[(np,)](A, B, partials, N, CHUNK=chunk, BLOCK=BLOCK)
    final_sum_kernel[(1,)](partials, output, np, BLOCK=triton.next_power_of_2(np))
