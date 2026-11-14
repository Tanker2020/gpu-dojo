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
def scan_aggregates_kernel(agg_a_ptr, agg_b_ptr, carry_a_ptr, carry_b_ptr, np):
    ra = 1.0
    rb = 0.0
    for p in range(np):
        tl.store(carry_a_ptr + p, ra)
        tl.store(carry_b_ptr + p, rb)
        aa = tl.load(agg_a_ptr + p)
        bb = tl.load(agg_b_ptr + p)
        rb = aa * rb + bb
        ra = aa * ra


@triton.jit
def apply_carry_kernel(h_ptr, aprod_ptr, carry_b_ptr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    block = idx // BLOCK
    c = tl.load(carry_b_ptr + block, mask=mask, other=0.0)
    ap = tl.load(aprod_ptr + idx, mask=mask, other=1.0)
    hv = tl.load(h_ptr + idx, mask=mask, other=0.0)
    tl.store(h_ptr + idx, ap * c + hv, mask=mask)


def solve(a, b, h, N):
    import torch
    BLOCK = 1024
    np = triton.cdiv(N, BLOCK)
    aprod = torch.empty((N,), device=a.device, dtype=torch.float32)
    agg_a = torch.empty((np,), device=a.device, dtype=torch.float32)
    agg_b = torch.empty((np,), device=a.device, dtype=torch.float32)
    carry_a = torch.empty((np,), device=a.device, dtype=torch.float32)
    carry_b = torch.empty((np,), device=a.device, dtype=torch.float32)
    block_recurrence_kernel[(np,)](a, b, h, aprod, agg_a, agg_b, N, BLOCK=BLOCK)
    scan_aggregates_kernel[(1,)](agg_a, agg_b, carry_a, carry_b, np)
    apply_carry_kernel[(np,)](h, aprod, carry_b, N, BLOCK=BLOCK)
