"""General matrix multiply: C = alpha * A @ B + beta * C.

A is float32 (M, K), B is float32 (K, N), C is float32 (M, N) and is also an
input (in/out). M, N, K are Python ints; alpha and beta are Python floats.
When beta == 0.0 the old contents of C must not be read (a test fills C with
NaN). M, N and K can be 1 or smaller than a tile, so every tile needs masks.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may do the matrix multiply on the host. The CUDA version is
a register-blocked SGEMM; in Triton use tl.dot.
"""
import triton
import triton.language as tl


@triton.jit
def gemm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, alpha, beta,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # TODO: this program owns the BM x BN tile of C at
    # (pid_m * BM, pid_n * BN). Loop over K in BK steps, load masked tiles of
    # A and B, and accumulate with tl.dot(..., input_precision="ieee").
    # tl.dot's fp32 default is TF32, which is too inaccurate for this check;
    # K can be 1 or 5, so pad the K tile with zeros.
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    offs = rm[:, None].to(tl.int64) * N + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptr + offs, 0.0, mask=mask)


def solve(A, B, C, M, N, K, alpha, beta):
    BM, BN, BK = 64, 64, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    gemm_kernel[grid](A, B, C, M, N, K, alpha, beta, BM=BM, BN=BN, BK=BK)
