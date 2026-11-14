"""SwiGLU: out[i] = silu(input[i]) * input[N+i].

input is a float32 CUDA tensor of 2N values: the gate half a=input[0:N]
and the value half b=input[N:2N]. out has N floats. N <= 16,000,000 in tests.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def swiglu_kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: load a[i] and b[i] from the two halves (offset N), compute
    # silu(a[i]) * b[i], and store it.
    pass


def solve(inp, out, N):
    BLOCK = 1024
    swiglu_kernel[(triton.cdiv(N, BLOCK),)](inp, out, N, BLOCK=BLOCK)
