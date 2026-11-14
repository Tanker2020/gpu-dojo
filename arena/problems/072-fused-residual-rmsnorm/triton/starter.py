"""Fused residual add + RMSNorm.

x and residual are float32 (M, N); weight has N entries; sum_out and out are
(M, N) outputs and start uninitialized. sum_out = x + residual; out =
sum_out * rsqrt(mean(sum_out^2) + eps) * weight. N <= 1,000,000 and
M*N <= 100,000,000; eps is inside the sqrt. Both outputs must be written.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def fused_rmsnorm_kernel(x_ptr, res_ptr, w_ptr, sum_ptr, out_ptr, n, eps, BLOCK: tl.constexpr):
    # TODO: one program per row: write sum_out while summing squares, then
    # re-read the row and write out.
    pass


def solve(x, residual, weight, sum_out, out, M, N, eps):
    BLOCK = 1024
    fused_rmsnorm_kernel[(M,)](x, residual, weight, sum_out, out, N, eps, BLOCK=BLOCK)
