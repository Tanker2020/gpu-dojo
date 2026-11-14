import triton
import triton.language as tl


@triton.jit
def mse_partial_kernel(pred_ptr, target_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    acc = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = (idx < n) & (idx < start + CHUNK)
        p = tl.load(pred_ptr + idx.to(tl.int64), mask=mask, other=0.0)
        t = tl.load(target_ptr + idx.to(tl.int64), mask=mask, other=0.0)
        d = p - t
        acc += tl.where(mask, d * d, 0.0)
    tl.store(part_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def final_mean_kernel(part_ptr, out_ptr, np, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(part_ptr + offs, mask=offs < np, other=0.0)
    tl.store(out_ptr, tl.sum(vals, axis=0) / n)


def solve(pred, target, out, N):
    BLOCK = 1024
    np = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, np)
    import torch
    partials = torch.empty((np,), device=pred.device, dtype=torch.float32)
    mse_partial_kernel[(np,)](pred, target, partials, N, CHUNK=chunk, BLOCK=BLOCK)
    final_mean_kernel[(1,)](partials, out, np, N, BLOCK=triton.next_power_of_2(np))
