import triton
import triton.language as tl


@triton.jit
def zero_kernel(count_ptr):
    tl.store(count_ptr, 0)


@triton.jit
def count_kernel(data_ptr, count_ptr, k, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(data_ptr + i.to(tl.int64), mask=mask, other=0)
    matches = (v == k) & mask
    tl.atomic_add(count_ptr, tl.sum(matches.to(tl.int32), axis=0))


def solve(data, count, K, N):
    BLOCK = 1024
    zero_kernel[(1,)](count)
    count_kernel[(triton.cdiv(N, BLOCK),)](data, count, K, N, BLOCK=BLOCK)
