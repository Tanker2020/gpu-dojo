import triton
import triton.language as tl


@triton.jit
def argmax_partial_kernel(input_ptr, pmax_ptr, pidx_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    lanes = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    best_idx = tl.full((BLOCK,), 0x7FFFFFFF, tl.int32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + lanes
        mask = (idx < n) & (idx < start + CHUNK)
        v = tl.load(input_ptr + idx.to(tl.int64), mask=mask, other=-float("inf"))
        better = (v > best) | ((v == best) & (idx < best_idx))
        best = tl.where(better, v, best)
        best_idx = tl.where(better, idx, best_idx)
    value = tl.max(best, axis=0)
    index = tl.min(tl.where(best == value, best_idx, 0x7FFFFFFF), axis=0)
    tl.store(pmax_ptr + pid, value)
    tl.store(pidx_ptr + pid, index)


@triton.jit
def argmax_final_kernel(pmax_ptr, pidx_ptr, out_ptr, np, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    mask = lanes < np
    v = tl.load(pmax_ptr + lanes, mask=mask, other=-float("inf"))
    idx = tl.load(pidx_ptr + lanes, mask=mask, other=0)
    value = tl.max(v, axis=0)
    res = tl.min(tl.where(v == value, idx, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr, res)


def solve(inp, output, N):
    import torch
    BLOCK = 1024
    np = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, np)
    pmax = torch.empty((np,), device=inp.device, dtype=torch.float32)
    pidx = torch.empty((np,), device=inp.device, dtype=torch.int32)
    argmax_partial_kernel[(np,)](inp, pmax, pidx, N, CHUNK=chunk, BLOCK=BLOCK)
    argmax_final_kernel[(1,)](pmax, pidx, output, np, BLOCK=triton.next_power_of_2(np))
