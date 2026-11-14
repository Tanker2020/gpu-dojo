import triton
import triton.language as tl


@triton.jit
def outer_kernel(u_ptr, v_ptr, out_ptr, m, n, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    mr = rows < m
    mc = cols < n
    u = tl.load(u_ptr + rows, mask=mr, other=0.0)
    v = tl.load(v_ptr + cols, mask=mc, other=0.0)
    offs = rows[:, None].to(tl.int64) * n + cols[None, :].to(tl.int64)
    tl.store(out_ptr + offs, u[:, None] * v[None, :], mask=mr[:, None] & mc[None, :])


def solve(u, v, out, M, N):
    BM, BN = 32, 64
    outer_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](u, v, out, M, N, BM=BM, BN=BN)
