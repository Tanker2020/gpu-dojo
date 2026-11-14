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
def zero_kernel(hist_ptr, B, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(hist_ptr + offs, 0, mask=offs < B)


@triton.jit
def histogram_kernel(input_ptr, hist_ptr, N, B, B2: tl.constexpr, BLOCK: tl.constexpr,
                     NPROG: tl.constexpr):
    # Each program keeps a private B2-bin histogram in registers and grid-strides
    # over the input. Only one atomic round per program is needed at the end,
    # instead of 1024 atomics per block. tl.histogram needs a power-of-two bin
    # count; extra bins stay zero because every input value is < B.
    pid = tl.program_id(0)
    local = tl.zeros((B2,), tl.int32)
    for start in range(pid * BLOCK, N, NPROG * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(input_ptr + offs, mask=mask, other=0)
        local += tl.histogram(x, B2, mask=mask)
    bins = tl.arange(0, B2)
    tl.atomic_add(hist_ptr + bins, local, mask=bins < B)


def solve(input, hist, N, B):
    BLOCK = 1024
    B2 = triton.next_power_of_2(B)
    zero_kernel[(1,)](hist, B, BLOCK=B2)
    nprog = min(1024, max(1, triton.cdiv(N, BLOCK)))
    histogram_kernel[(nprog,)](input, hist, N, B, B2=B2, BLOCK=BLOCK, NPROG=nprog)
