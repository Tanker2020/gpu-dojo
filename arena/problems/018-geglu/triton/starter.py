"""GeGLU: out[i] = gelu_tanh(input[i]) * input[N+i].

input is a float32 CUDA tensor of 2N values: the gate half a=input[0:N]
and the value half b=input[N:2N]. out has N floats. N <= 16,000,000 in tests.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def geglu_kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: GELU with the tanh approximation on a[i], multiplied by b = input[N+i].
    pass


def solve(inp, out, N):
    BLOCK = 1024
    geglu_kernel[(triton.cdiv(N, BLOCK),)](inp, out, N, BLOCK=BLOCK)
