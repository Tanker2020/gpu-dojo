import triton
import triton.language as tl


@triton.jit
def distance_kernel(p_ptr, q_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    i64 = i.to(tl.int64)
    p0 = tl.load(p_ptr + 3 * i64, mask=mask)
    p1 = tl.load(p_ptr + 3 * i64 + 1, mask=mask)
    p2 = tl.load(p_ptr + 3 * i64 + 2, mask=mask)
    q0 = tl.load(q_ptr + 3 * i64, mask=mask)
    q1 = tl.load(q_ptr + 3 * i64 + 1, mask=mask)
    q2 = tl.load(q_ptr + 3 * i64 + 2, mask=mask)
    d = (p0 - q0) * (p0 - q0) + (p1 - q1) * (p1 - q1) + (p2 - q2) * (p2 - q2)
    tl.store(out_ptr + i64, tl.sqrt(d), mask=mask)


def solve(p, q, out, N):
    BLOCK = 1024
    distance_kernel[(triton.cdiv(N, BLOCK),)](p, q, out, N, BLOCK=BLOCK)
