import triton
import triton.language as tl


@triton.jit
def reverse_kernel(data_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = n - 1 - i
    mask = i < j
    a = tl.load(data_ptr + i, mask=mask)
    b = tl.load(data_ptr + j, mask=mask)
    tl.store(data_ptr + i, b, mask=mask)
    tl.store(data_ptr + j, a, mask=mask)


def solve(data, N):
    BLOCK = 512
    reverse_kernel[(triton.cdiv(N, 2 * BLOCK),)](data, N, BLOCK=BLOCK)
