# This naive version is slower because it uses a two-level prefix: one scalar
# pass over the block sums per block, then a scalar scan of each block. Queries
# are still vectorized, but the prefix is much less parallel than the solution.
import torch
import triton
import triton.language as tl


@triton.jit
def block_sum_kernel(a_ptr, totals_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(a_ptr + idx.to(tl.int64), mask=idx < n, other=0.0)
    tl.store(totals_ptr + pid, tl.sum(v, axis=0))


@triton.jit
def block_prefix_kernel(a_ptr, totals_ptr, pref_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = 0.0
    for p in range(0, pid):
        off += tl.load(totals_ptr + p)
    acc = off
    for j in range(0, BLOCK):
        idx = pid * BLOCK + j
        if idx < n:
            acc += tl.load(a_ptr + idx)
            tl.store(pref_ptr + 1 + idx, acc)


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
    BLOCK = 1024
    np = triton.cdiv(N, BLOCK)
    pref = torch.zeros((N + 1,), device=A.device, dtype=torch.float32)
    totals = torch.empty((np,), device=A.device, dtype=torch.float32)
    block_sum_kernel[(np,)](A, totals, N, BLOCK=BLOCK)
    block_prefix_kernel[(np,)](A, totals, pref, N, BLOCK=BLOCK)
    query_kernel[(triton.cdiv(Q, BLOCK),)](pref, L, R, out, Q, BLOCK=BLOCK)
