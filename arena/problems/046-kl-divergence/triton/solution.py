import triton
import triton.language as tl


@triton.jit
def kl_kernel(p_ptr, q_ptr, out_ptr, n, c, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, c, BLOCK):
        j = start + lanes
        mask = j < c
        p = tl.load(p_ptr + row64 * c + j, mask=mask, other=0.0)
        q = tl.load(q_ptr + row64 * c + j, mask=mask, other=1.0)
        term = tl.where(p > 0.0, p * tl.log(p / q), 0.0)
        acc += tl.where(mask, term, 0.0)
    tl.store(out_ptr + row, tl.sum(acc, axis=0))


def solve(P, Q, out, N, C):
    BLOCK = 1024
    kl_kernel[(N,)](P, Q, out, N, C, BLOCK=BLOCK)
