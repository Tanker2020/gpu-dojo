import triton
import triton.language as tl


@triton.jit
def interleave_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    i64 = i.to(tl.int64)
    a = tl.load(a_ptr + i64, mask=mask)
    b = tl.load(b_ptr + i64, mask=mask)
    tl.store(out_ptr + 2 * i64, a, mask=mask)
    tl.store(out_ptr + 2 * i64 + 1, b, mask=mask)


def solve(a, b, out, N):
    BLOCK = 1024
    interleave_kernel[(triton.cdiv(N, BLOCK),)](a, b, out, N, BLOCK=BLOCK)
