import triton
import triton.language as tl


@triton.jit
def prefix_block_kernel(a_ptr, pref_ptr, totals_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(a_ptr + offs.to(tl.int64), mask=mask, other=0.0)
    c = tl.cumsum(v, axis=0)
    tl.store(pref_ptr + 1 + offs.to(tl.int64), c, mask=mask)
    tl.store(totals_ptr + pid, tl.sum(v, axis=0))


@triton.jit
def totals_scan_kernel(totals_ptr, offsets_ptr, np):
    acc = 0.0
    for i in range(np):
        t = tl.load(totals_ptr + i)
        tl.store(offsets_ptr + i, acc)
        acc += t


@triton.jit
def add_offsets_kernel(pref_ptr, offsets_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = tl.load(offsets_ptr + pid)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    v = tl.load(pref_ptr + 1 + idx.to(tl.int64), mask=mask, other=0.0)
    tl.store(pref_ptr + 1 + idx.to(tl.int64), v + off, mask=mask)


@triton.jit
def query_kernel(pref_ptr, l_ptr, r_ptr, out_ptr, q, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < q
    l = tl.load(l_ptr + i, mask=mask, other=0)
    r = tl.load(r_ptr + i, mask=mask, other=0)
    left = tl.where(l > 0, tl.load(pref_ptr + l.to(tl.int64), mask=mask & (l > 0), other=0.0), 0.0)
    right = tl.load(pref_ptr + r.to(tl.int64) + 1, mask=mask, other=0.0)
    tl.store(out_ptr + i, tl.where(l <= r, right - left, 0.0), mask=mask)


def solve(A, L, R, out, N, Q):
    import torch
    BLOCK = 1024
    np = triton.cdiv(N, BLOCK)
    pref = torch.zeros((N + 1,), device=A.device, dtype=torch.float32)
    totals = torch.empty((np,), device=A.device, dtype=torch.float32)
    offsets = torch.empty((np,), device=A.device, dtype=torch.float32)
    prefix_block_kernel[(np,)](A, pref, totals, N, BLOCK=BLOCK)
    totals_scan_kernel[(1,)](totals, offsets, np)
    add_offsets_kernel[(np,)](pref, offsets, N, BLOCK=BLOCK)
    query_kernel[(triton.cdiv(Q, BLOCK),)](pref, L, R, out, Q, BLOCK=BLOCK)
