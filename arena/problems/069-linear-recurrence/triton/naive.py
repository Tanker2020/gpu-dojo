# This naive version is slower because one program owns a large block, scans it
# sequentially, and then re-sums all previous block aggregates to get its carry.
# The solution scans the block aggregates once and has a separate fixup pass.
import torch
import triton
import triton.language as tl


@triton.jit
def block_recurrence_kernel(a_ptr, b_ptr, h_ptr, aprod_ptr, agg_a_ptr, agg_b_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ca = 1.0
    cb = 0.0
    for j in range(0, BLOCK):
        idx = pid * BLOCK + j
        if idx < n:
            av = tl.load(a_ptr + idx)
            bv = tl.load(b_ptr + idx)
            cb = av * cb + bv
            ca = ca * av
            tl.store(h_ptr + idx, cb)
            tl.store(aprod_ptr + idx, ca)
    tl.store(agg_a_ptr + pid, ca)
    tl.store(agg_b_ptr + pid, cb)


@triton.jit
def apply_block_kernel(h_ptr, aprod_ptr, agg_a_ptr, agg_b_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ra = 1.0
    rb = 0.0
    for p in range(0, pid):
        aa = tl.load(agg_a_ptr + p)
        bb = tl.load(agg_b_ptr + p)
        rb = aa * rb + bb
        ra = aa * ra
    for j in range(0, BLOCK):
        idx = pid * BLOCK + j
        if idx < n:
            hv = tl.load(h_ptr + idx)
            ap = tl.load(aprod_ptr + idx)
            tl.store(h_ptr + idx, ap * rb + hv)


def solve(a, b, h, N):
    BLOCK = 4096
    np = triton.cdiv(N, BLOCK)
    aprod = torch.empty((N,), device=a.device, dtype=torch.float32)
    agg_a = torch.empty((np,), device=a.device, dtype=torch.float32)
    agg_b = torch.empty((np,), device=a.device, dtype=torch.float32)
    block_recurrence_kernel[(np,)](a, b, h, aprod, agg_a, agg_b, N, BLOCK=BLOCK)
    apply_block_kernel[(np,)](h, aprod, agg_a, agg_b, N, BLOCK=BLOCK)
