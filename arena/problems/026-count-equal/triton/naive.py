# This naive version is slower because every matching element performs its own
# atomic_add on the same address, so millions of atomics serialize. The
# solution reduces a whole block first and does one atomic per block. The
# 64-element blocks also create many more programs than the reference.
import triton
import triton.language as tl


@triton.jit
def zero_kernel(count_ptr):
    tl.store(count_ptr, 0)


@triton.jit
def count_atomic_kernel(data_ptr, count_ptr, k, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(data_ptr + i.to(tl.int64), mask=mask, other=0)
    match = (v == k) & mask
    ptrs = count_ptr + tl.zeros((BLOCK,), tl.int32)
    tl.atomic_add(ptrs, 1, mask=match)


def solve(data, count, K, N):
    BLOCK = 64
    zero_kernel[(1,)](count)
    count_atomic_kernel[(triton.cdiv(N, BLOCK),)](data, count, K, N, BLOCK=BLOCK)
