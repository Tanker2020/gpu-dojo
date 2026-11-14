"""Threshold: out[i] = 255 if image[i] > T else 0.

image and out are uint8 CUDA tensors of N bytes; T is a Python int in
[0,255]. N is at most 100,000,000 in tests; the comparison is strictly >.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def threshold_kernel(image_ptr, out_ptr, t, n, BLOCK: tl.constexpr):
    # TODO: compare each masked byte to t and store 255 or 0.
    pass


def solve(image, out, T, N):
    BLOCK = 1024
    threshold_kernel[(triton.cdiv(N, BLOCK),)](image, out, T, N, BLOCK=BLOCK)
