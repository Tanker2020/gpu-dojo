"""General matrix multiply: C = alpha * A @ B + beta * C.

A is float32 (M, K), B is float32 (K, N), C is float32 (M, N) and is also an
input (in/out). M, N, K are Python ints; alpha and beta are Python floats.
When beta == 0.0 the old contents of C must not be read (a test fills C with
NaN). M, N and K can be 1 or smaller than a tile, so every tile needs masks.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may do the matrix multiply on the host. The CUDA version is
a register-blocked SGEMM; in Triton use tl.dot.
"""
# This naive version is slower because it uses 32x32 tiles with a 16-deep K
# step: 4x more output tiles, 2x more K iterations, and less data reuse per
# tl.dot. The arithmetic is identical.
import triton
import triton.language as tl


@triton.jit
def gemm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, alpha, beta,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None].to(tl.int64) * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + rk[:, None].to(tl.int64) * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    acc = acc * alpha
    offs = rm[:, None].to(tl.int64) * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if beta != 0.0:
        c = tl.load(c_ptr + offs, mask=mask, other=0.0)
        acc = acc + beta * c
    tl.store(c_ptr + offs, acc, mask=mask)


def solve(A, B, C, M, N, K, alpha, beta):
    BM, BN, BK = 16, 16, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    gemm_kernel[grid](A, B, C, M, N, K, alpha, beta, BM=BM, BN=BN, BK=BK)
