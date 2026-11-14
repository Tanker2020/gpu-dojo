import triton
import triton.language as tl


@triton.jit
def copy_kernel(in_ptr, out_ptr, m, n, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    mask = (rows[:, None] < m) & (cols[None, :] < n)
    offs = rows[:, None].to(tl.int64) * n + cols[None, :].to(tl.int64)
    v = tl.load(in_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, v, mask=mask)


def solve(inp, out, M, N):
    BM, BN = 32, 64
    copy_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](inp, out, M, N, BM=BM, BN=BN)
