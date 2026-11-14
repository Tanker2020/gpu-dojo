"""Batch normalization over the column dimension.

input and output are float32 CUDA tensors of shape (N, C), row-major; gamma and
beta have C floats; eps is a Python float. Normalize down each column with the
biased variance. N*C <= 100,000,000; N can be 262,144 and C can be 20,000.
Use a two-pass mean/centred-square reduction; every output written.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def sum_partial_kernel(x_ptr, sums_ptr, n, c, BM: tl.constexpr, BC: tl.constexpr):
    # TODO: reduce BM rows at a time down each column and store per-row-block sums.
    pass


def solve(inp, gamma, beta, out, N, C, eps):
    # TODO: partial sums -> mean -> centred-square partials -> rstd -> normalize.
    pass
