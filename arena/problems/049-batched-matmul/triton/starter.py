"""Batched matrix multiply: C[z] = A[z] @ B[z].

A is float32 (batch, M, K), B is (batch, K, N), C is (batch, M, N) and starts
uninitialized. batch*M*K etc. <= 50M; batch can be 4096 (small matrices)
or 8 (1024 x 1024). Use tl.dot with input_precision="ieee" and mask every
tile; all offsets are 64-bit.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def bmm_kernel(a_ptr, b_ptr, c_ptr, batch, m, n, k,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # TODO: one program owns a BM x BN tile of matrix z = program_id(2).
    # Accumulate A[z] tile @ B[z] tile with tl.dot(..., input_precision="ieee").
    pass


def solve(A, B, C, batch, M, N, K):
    BM, BN, BK = 64, 64, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), batch)
    bmm_kernel[grid](A, B, C, batch, M, N, K, BM=BM, BN=BN, BK=BK)
