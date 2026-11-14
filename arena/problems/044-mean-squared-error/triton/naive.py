# This naive version is slower because it materialises every squared error in a
# scratch array and then reduces it: 8 extra bytes of DRAM traffic per element
# instead of fusing the difference and the square into the reduction.
import torch
import triton
import triton.language as tl


@triton.jit
def squared_error_kernel(pred_ptr, target_ptr, tmp_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    p = tl.load(pred_ptr + idx.to(tl.int64), mask=mask)
    t = tl.load(target_ptr + idx.to(tl.int64), mask=mask)
    d = p - t
    tl.store(tmp_ptr + idx.to(tl.int64), d * d, mask=mask)


@triton.jit
def mse_partial_kernel(tmp_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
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
def mean_final_kernel(part_ptr, out_ptr, np, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(part_ptr + offs, mask=offs < np, other=0.0)
    tl.store(out_ptr, tl.sum(v, axis=0) / n)


def solve(pred, target, out, N):
    BLOCK = 1024
    tmp = torch.empty_like(pred)
    squared_error_kernel[(triton.cdiv(N, BLOCK),)](pred, target, tmp, N, BLOCK=BLOCK)
    np = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, np)
    partials = torch.empty((np,), device=pred.device, dtype=torch.float32)
    mse_partial_kernel[(np,)](tmp, partials, N, CHUNK=chunk, BLOCK=BLOCK)
    mean_final_kernel[(1,)](partials, out, np, N, BLOCK=triton.next_power_of_2(np))
