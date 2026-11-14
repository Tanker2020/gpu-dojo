"""Histogram of integer values.

input is an int32 CUDA tensor of shape (N,); every value is in [0, B).
hist is an int32 CUDA tensor of shape (B,) and starts uninitialized: you must
zero all B bins before counting. N and B are Python ints. B can be 1, 3, 7,
256, 1000 or 1024, so it is not always a power of two.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the counts on the host.
"""
# This naive version is slower because it launches one program per 1024-element
# block and merges every block histogram into the global one: with B = 1024
# that is up to 1024 global atomics per block, while the solution keeps one
# private histogram per program and pays one atomic round per program.
import triton
import triton.language as tl


@triton.jit
def zero_kernel(hist_ptr, B, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(hist_ptr + offs, 0, mask=offs < B)


@triton.jit
def histogram_naive_kernel(input_ptr, hist_ptr, N, B, B2: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(input_ptr + offs, mask=mask, other=0)
    h = tl.histogram(x, B2, mask=mask)
    bins = tl.arange(0, B2)
    tl.atomic_add(hist_ptr + bins, h, mask=bins < B)


def solve(input, hist, N, B):
    BLOCK = 1024
    B2 = triton.next_power_of_2(B)
    zero_kernel[(1,)](hist, B, BLOCK=B2)
    histogram_naive_kernel[(triton.cdiv(N, BLOCK),)](input, hist, N, B, B2=B2, BLOCK=BLOCK)
