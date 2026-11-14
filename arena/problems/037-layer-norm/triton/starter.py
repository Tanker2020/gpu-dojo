"""Layer normalization over the last dimension.

input and output are float32 CUDA tensors of shape (M, N), row-major; gamma and
beta have N floats; eps is a Python float. Use the biased variance and a
two-pass mean/centred-square reduction (E[x^2]-mean^2 is not accurate enough).
M,N <= 200,000 and M*N <= 100,000,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def layer_norm_kernel(x_ptr, gamma_ptr, beta_ptr, out_ptr, m, n, eps, BLOCK: tl.constexpr):
    # TODO: one program owns one row: mean, then centred variance, then
    # (x - mean) * rsqrt(var + eps) * gamma + beta for every element.
    pass


def solve(inp, gamma, beta, out, M, N, eps):
    BLOCK = 1024
    layer_norm_kernel[(M,)](inp, gamma, beta, out, M, N, eps, BLOCK=BLOCK)
