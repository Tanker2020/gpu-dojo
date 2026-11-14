import triton
import triton.language as tl


@triton.jit
def hgemm_kernel(a_ptr, b_ptr, c_ptr, m, n, k,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, k, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rows[:, None].to(tl.int64) * k + rk[None, :].to(tl.int64),
                    mask=(rows[:, None] < m) & (rk[None, :] < k), other=0.0).to(tl.float16)
        b = tl.load(b_ptr + rk[:, None].to(tl.int64) * n + cols[None, :].to(tl.int64),
                    mask=(rk[:, None] < k) & (cols[None, :] < n), other=0.0).to(tl.float16)
        acc = tl.dot(a, b, acc)
    offs = rows[:, None].to(tl.int64) * n + cols[None, :].to(tl.int64)
    tl.store(c_ptr + offs, acc.to(tl.float16), mask=(rows[:, None] < m) & (cols[None, :] < n))


def solve(A, B, C, M, N, K):
    BM, BN, BK = 64, 64, 32
    hgemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](A, B, C, M, N, K, BM=BM, BN=BN, BK=BK)
