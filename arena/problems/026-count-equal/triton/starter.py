"""Count the elements equal to K.

data is int32 of N values; count is an int32 tensor of one element whose
initial contents are undefined, and K is a Python int. N <= 50,000,000 in
tests; the count can reach N but fits int32. Set count[0] yourself.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def zero_kernel(count_ptr):
    tl.store(count_ptr, 0)


@triton.jit
def count_kernel(data_ptr, count_ptr, k, n, BLOCK: tl.constexpr):
    # TODO: zero_kernel already reset count; each program sums its matches and adds that
    # partial sum with one atomic_add.
    pass


def solve(data, count, K, N):
    BLOCK = 1024
    zero_kernel[(1,)](count)
    count_kernel[(triton.cdiv(N, BLOCK),)](data, count, K, N, BLOCK=BLOCK)
