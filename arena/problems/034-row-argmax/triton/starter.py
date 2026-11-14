"""Row-wise argmax: output[i] = index of the largest value in row i.

input is a float32 CUDA tensor of shape (M, N), row-major; output has M int32
values. Ties return the smallest column. M,N <= 200,000 and M*N <= 100,000,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def row_argmax_kernel(input_ptr, out_ptr, m, n, BLOCK: tl.constexpr):
    # TODO: one program owns one row. Track the best value and the leftmost
    # index across masked chunks, then store the column index in output[row].
    pass


def solve(inp, out, M, N):
    BLOCK = 1024
    row_argmax_kernel[(M,)](inp, out, M, N, BLOCK=BLOCK)
