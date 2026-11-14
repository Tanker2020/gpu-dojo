import torch
import triton
import triton.language as tl


@triton.jit
def partial_sum_kernel(x_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    acc = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = (idx < n) & (idx < start + CHUNK)
        acc += tl.load(x_ptr + idx, mask=mask, other=0.0)
    tl.store(part_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def final_sum_kernel(part_ptr, out_ptr, p, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(part_ptr + offs, mask=offs < p, other=0.0)
    tl.store(out_ptr, tl.sum(vals, axis=0))


def solve(input, output, N):
    BLOCK = 1024
    nblocks = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, nblocks)
    partials = torch.empty((nblocks,), device=input.device, dtype=torch.float32)
    partial_sum_kernel[(nblocks,)](input, partials, N, CHUNK=chunk, BLOCK=BLOCK)
    final_sum_kernel[(1,)](partials, output, nblocks, BLOCK=triton.next_power_of_2(nblocks))
