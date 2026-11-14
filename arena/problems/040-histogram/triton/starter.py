"""Histogram of integer values.

input is an int32 CUDA tensor of shape (N,); every value is in [0, B).
hist is an int32 CUDA tensor of shape (B,) and starts uninitialized: you must
zero all B bins before counting. N and B are Python ints. B can be 1, 3, 7,
256, 1000 or 1024, so it is not always a power of two.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the counts on the host.
"""
import triton
import triton.language as tl


@triton.jit
def histogram_kernel(input_ptr, hist_ptr, N, B, BLOCK: tl.constexpr):
    # TODO: zero the B bins, then count. tl.histogram(x, BINS, mask=...) counts
    # the values in one block into a vector of BINS bins (BINS must be a power
    # of two), and tl.atomic_add adds that vector into the global histogram.
    offs = tl.arange(0, BLOCK)
    tl.store(hist_ptr + offs, 0, mask=offs < B)


def solve(input, hist, N, B):
    BLOCK = 1024
    histogram_kernel[(1,)](input, hist, N, B, BLOCK=triton.next_power_of_2(B))
