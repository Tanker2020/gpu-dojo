"""ReLU: out[i] = max(x[i], 0).

x and out are float32 CUDA tensors of shape (N,). N is at most 25,000,000 in
the tests; the last block is partial. Exact check; -0.0 equals +0.0.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: load a masked block of x and store max(x, 0) for every element.
    pass


def solve(x, out, N):
    BLOCK = 1024
    relu_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)
