import triton
import triton.language as tl


@triton.jit
def gather_kernel(src_ptr, idx_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    idx = tl.load(idx_ptr + i.to(tl.int64), mask=mask, other=0)
    value = tl.load(src_ptr + idx, mask=mask)
    tl.store(out_ptr + i.to(tl.int64), value, mask=mask)


def solve(src, idx, out, M, N):
    BLOCK = 1024
    gather_kernel[(triton.cdiv(N, BLOCK),)](src, idx, out, N, BLOCK=BLOCK)
