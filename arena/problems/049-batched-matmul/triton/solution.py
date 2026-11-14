import triton
import triton.language as tl


@triton.jit
def bmm_kernel(a_ptr, b_ptr, c_ptr, batch, m, n, k,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    z = tl.program_id(2)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    a_base = z.to(tl.int64) * m * k
    b_base = z.to(tl.int64) * k * n
    for k0 in range(0, k, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + a_base + rows[:, None].to(tl.int64) * k + rk[None, :].to(tl.int64),
                    mask=(rows[:, None] < m) & (rk[None, :] < k), other=0.0)
        b = tl.load(b_ptr + b_base + rk[:, None].to(tl.int64) * n + cols[None, :].to(tl.int64),
                    mask=(rk[:, None] < k) & (cols[None, :] < n), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    offs = z.to(tl.int64) * m * n + rows[:, None].to(tl.int64) * n + cols[None, :].to(tl.int64)
    tl.store(c_ptr + offs, acc, mask=(rows[:, None] < m) & (cols[None, :] < n))


def solve(A, B, C, batch, M, N, K):
    BM, BN, BK = 64, 64, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), batch)
    bmm_kernel[grid](A, B, C, batch, M, N, K, BM=BM, BN=BN, BK=BK)
