"""First-order linear recurrence h[t] = a[t]*h[t-1] + b[t].

a and b are float32 (N,); h is (N,) and starts uninitialized. h[-1] = 0.
N <= 48,000,001. The affine maps compose associatively; a two-level block
scan is enough (no element-wise Python loop).
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def block_recurrence_kernel(a_ptr, b_ptr, h_ptr, aprod_ptr, agg_a_ptr, agg_b_ptr, n, BLOCK: tl.constexpr):
    # TODO: each block runs its local recurrence, stores the local h and the
    # running product of a (aprod), and publishes the block affine map.
    pass


def solve(a, b, h, N):
    # TODO: local block scans, a scan of block maps, then add the carry.
    pass
