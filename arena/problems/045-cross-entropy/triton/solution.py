import triton
import triton.language as tl


@triton.jit
def ce_row_kernel(x_ptr, labels_ptr, losses_ptr, n, c, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    for start in range(0, c, BLOCK):
        j = start + lanes
        v = tl.load(x_ptr + row64 * c + j, mask=j < c, other=-float("inf"))
        best = tl.maximum(best, v)
    mx = tl.max(best, axis=0)
    s = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, c, BLOCK):
        j = start + lanes
        v = tl.load(x_ptr + row64 * c + j, mask=j < c, other=-float("inf"))
        s += tl.where(j < c, tl.exp(v - mx), 0.0)
    lse = mx + tl.log(tl.sum(s, axis=0))
    label = tl.load(labels_ptr + row)
    logit = tl.load(x_ptr + row64 * c + label.to(tl.int64))
    tl.store(losses_ptr + row, lse - logit)


@triton.jit
def loss_partial_kernel(losses_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * CHUNK
    acc = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, CHUNK, BLOCK):
        idx = start + off + tl.arange(0, BLOCK)
        mask = (idx < n) & (idx < start + CHUNK)
        v = tl.load(losses_ptr + idx, mask=mask, other=0.0)
        acc += tl.where(mask, v, 0.0)
    tl.store(part_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def mean_final_kernel(part_ptr, out_ptr, np, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(part_ptr + offs, mask=offs < np, other=0.0)
    tl.store(out_ptr, tl.sum(v, axis=0) / n)


def solve(logits, labels, out, N, C):
    import torch
    BLOCK = 1024
    losses = torch.empty((N,), device=logits.device, dtype=torch.float32)
    np = min(1024, triton.cdiv(N, BLOCK))
    chunk = triton.cdiv(N, np)
    partials = torch.empty((np,), device=logits.device, dtype=torch.float32)
    ce_row_kernel[(N,)](logits, labels, losses, N, C, BLOCK=BLOCK)
    loss_partial_kernel[(np,)](losses, partials, N, CHUNK=chunk, BLOCK=BLOCK)
    mean_final_kernel[(1,)](partials, out, np, N, BLOCK=triton.next_power_of_2(np))
