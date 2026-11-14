import triton
import triton.language as tl


@triton.jit
def max_partial_kernel(x_ptr, pmax_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = (idx < n) & (idx < start + CHUNK)
        v = tl.load(x_ptr + idx.to(tl.int64), mask=mask, other=-float("inf"))
        best = tl.maximum(best, v)
    tl.store(pmax_ptr + pid, tl.max(best, axis=0))


@triton.jit
def max_final_kernel(pmax_ptr, max_ptr, np, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(pmax_ptr + offs, mask=offs < np, other=-float("inf"))
    tl.store(max_ptr, tl.max(v, axis=0))


@triton.jit
def exp_partial_kernel(x_ptr, out_ptr, psum_ptr, mx_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    mx = tl.load(mx_ptr)
    acc = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = (idx < n) & (idx < start + CHUNK)
        v = tl.load(x_ptr + idx.to(tl.int64), mask=mask, other=0.0)
        e = tl.exp(v - mx)
        tl.store(out_ptr + idx.to(tl.int64), e, mask=mask)
        acc += tl.where(mask, e, 0.0)
    tl.store(psum_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def sum_final_kernel(psum_ptr, sum_ptr, np, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(psum_ptr + offs, mask=offs < np, other=0.0)
    tl.store(sum_ptr, tl.sum(v, axis=0))


@triton.jit
def normalize_kernel(out_ptr, sum_ptr, n, BLOCK: tl.constexpr):
    inv = 1.0 / tl.load(sum_ptr)
    for start in range(0, n, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n
        v = tl.load(out_ptr + idx.to(tl.int64), mask=mask, other=0.0)
        tl.store(out_ptr + idx.to(tl.int64), v * inv, mask=mask)


def solve(inp, out, N):
    import torch
    BLOCK = 1024
    np = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, np)
    pmax = torch.empty((np,), device=inp.device, dtype=torch.float32)
    psum = torch.empty((np,), device=inp.device, dtype=torch.float32)
    mx = torch.empty((1,), device=inp.device, dtype=torch.float32)
    sm = torch.empty((1,), device=inp.device, dtype=torch.float32)
    max_partial_kernel[(np,)](inp, pmax, N, CHUNK=chunk, BLOCK=BLOCK)
    max_final_kernel[(1,)](pmax, mx, np, BLOCK=triton.next_power_of_2(np))
    exp_partial_kernel[(np,)](inp, out, psum, mx, N, CHUNK=chunk, BLOCK=BLOCK)
    sum_final_kernel[(1,)](psum, sm, np, BLOCK=triton.next_power_of_2(np))
    normalize_kernel[(1,)](out, sm, N, BLOCK=BLOCK)
