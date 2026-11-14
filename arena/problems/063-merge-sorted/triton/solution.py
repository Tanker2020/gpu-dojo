import triton
import triton.language as tl


@triton.jit
def merge_kernel(a_ptr, b_ptr, out_ptr, n, m, BLOCK: tl.constexpr):
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = k < n + m
    d = k + 1
    lo = tl.maximum(0, d - m)
    hi = tl.minimum(d, n)
    for _ in range(32):
        active = mask & (lo < hi)
        mid = (lo + hi) // 2
        av = tl.load(a_ptr + mid, mask=active & (mid < n), other=float("inf"))
        bj = tl.load(b_ptr + d - mid - 1, mask=active & (d - mid - 1 >= 0) & (d - mid - 1 < m), other=float("inf"))
        take = active & (av <= bj)
        lo = tl.where(take, mid + 1, lo)
        hi = tl.where(active & (av > bj), mid, hi)
    i = lo
    j = d - i
    av = tl.load(a_ptr + i - 1, mask=mask & (i > 0), other=float("inf"))
    bv = tl.load(b_ptr + j - 1, mask=mask & (j > 0), other=float("inf"))
    take_a = (j == 0) | ((i > 0) & (av > bv))
    tl.store(out_ptr + k, tl.where(take_a, av, bv), mask=mask)


def solve(A, B, out, n, m):
    BLOCK = 512
    merge_kernel[(triton.cdiv(n + m, BLOCK),)](A, B, out, n, m, BLOCK=BLOCK)
