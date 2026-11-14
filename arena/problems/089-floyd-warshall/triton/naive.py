# This naive version is slower because every step has only V programs, one per
# row, and each program walks all V columns with a scalar load/store loop. The
# solution uses 8 x 128 tiles, so it has thousands of programs per step and
# vectorized, coalesced 128-wide row segments.
import triton
import triton.language as tl

INF = 1000000000
HALF = INF // 2


@triton.jit
def fw_copy(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=m, other=0), mask=m)


@triton.jit
def fw_row_step(d_ptr, V, k):
    i = tl.program_id(0)
    dik = tl.load(d_ptr + i * V + k)
    j = 0
    while j < V:
        dkj = tl.load(d_ptr + k * V + j)
        cur = tl.load(d_ptr + i * V + j)
        tl.store(d_ptr + i * V + j, tl.minimum(cur, dik + dkj))
        j += 1


@triton.jit
def fw_finish(d_ptr, n, half, inf, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(d_ptr + offs, mask=m, other=0)
    tl.store(d_ptr + offs, tl.where(v >= half, inf, v), mask=m)


def solve(W, D, V):
    n = V * V
    BLOCK = 1024
    fw_copy[(triton.cdiv(n, BLOCK),)](W, D, n, BLOCK=BLOCK)
    for k in range(V):
        fw_row_step[(V,)](D, V, k)
    fw_finish[(triton.cdiv(n, BLOCK),)](D, n, HALF, INF, BLOCK=BLOCK)
