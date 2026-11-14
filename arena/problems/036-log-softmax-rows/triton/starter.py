"""Row-wise log-softmax.

input and output are float32 CUDA tensors of shape (M, N), row-major. For each
row use the stable log-sum-exp: output[i,j] = x[i,j] - (max + log(sum exp(x-max))).
M,N <= 200,000 and M*N <= 100,000,000; inputs reach +/-1000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def log_softmax_kernel(x_ptr, out_ptr, m, n, BLOCK: tl.constexpr):
    # TODO: one program owns one row: find the row maximum, sum exp(x-max), then
    # write x - max - log(sum). All three passes are masked.
    pass


def solve(inp, out, M, N):
    BLOCK = 1024
    log_softmax_kernel[(M,)](inp, out, M, N, BLOCK=BLOCK)
