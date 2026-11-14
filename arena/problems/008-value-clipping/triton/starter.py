"""Clamp: out[i] = min(max(x[i], lo), hi).

x and out are float32 CUDA tensors of shape (N,); lo and hi are Python
floats with lo <= hi. N <= 25,000,000 in tests; exact check.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def clip_kernel(x_ptr, out_ptr, lo, hi, n, BLOCK: tl.constexpr):
    # TODO: clamp every element to [lo, hi] and store it.
    pass


def solve(x, out, lo, hi, N):
    BLOCK = 1024
    clip_kernel[(triton.cdiv(N, BLOCK),)](x, out, lo, hi, N, BLOCK=BLOCK)
