"""FP16 matrix multiply with an FP32 accumulator.

A is float16 (M, K), B is float16 (K, N), C is float16 (M, N) and starts
uninitialized. K can be 1, 2 or 1000 (pad it to the dot block). Accumulate in
fp32 and round once when storing. M*N <= 40,000,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def hgemm_kernel(a_ptr, b_ptr, c_ptr, m, n, k,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # TODO: load fp16 tiles, accumulate tl.dot in fp32, and store fp16 once.
    pass


def solve(A, B, C, M, N, K):
    BM, BN, BK = 64, 64, 32
    hgemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](A, B, C, M, N, K, BM=BM, BN=BN, BK=BK)
