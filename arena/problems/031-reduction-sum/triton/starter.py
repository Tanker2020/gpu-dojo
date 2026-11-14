"""Sum of an array.

input is a float32 CUDA tensor of shape (N,); output is a float32 CUDA tensor
of shape (1,) and starts uninitialized. N is a Python int and is at most
40,000,000 in the tests. A block's tl.sum is only one partial sum, so the
block totals still have to be combined.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.sum may compute the answer on the host.
"""
import triton
import triton.language as tl


@triton.jit
def sum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: accumulate a block of values in a vector, reduce it with tl.sum,
    # then add the block total to the output (a second pass or one atomic).
    tl.store(out_ptr, 0.0)


def solve(input, output, N):
    BLOCK = 1024
    sum_kernel[(1,)](input, output, N, BLOCK=BLOCK)
