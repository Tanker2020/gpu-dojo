"""RMS normalization over the last dimension.

input and output are float32 CUDA tensors of shape (M, N), row-major; gamma has
N floats; eps is a Python float. rstd = rsqrt(mean(x^2) + eps); rows of zeros
must produce zeros, not NaN. M,N <= 200,000 and M*N <= 100,000,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def rms_norm_kernel(x_ptr, gamma_ptr, out_ptr, m, n, eps, BLOCK: tl.constexpr):
    # TODO: one program owns one row: sum x*x, rstd = rsqrt(sum/N + eps), then
    # write x * rstd * gamma for every element.
    pass


def solve(inp, gamma, out, M, N, eps):
    BLOCK = 1024
    rms_norm_kernel[(M,)](inp, gamma, out, M, N, eps, BLOCK=BLOCK)
