# This naive version is slower because one program owns one row and walks both
# P and Q with scalar loads. With many long rows only a few thousand programs
# exist, and each warp reads addresses C floats apart.
import triton
import triton.language as tl


@triton.jit
def kl_naive_kernel(p_ptr, q_ptr, out_ptr, n, c):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    s = 0.0
    for j in range(0, c):
        p = tl.load(p_ptr + row64 * c + j)
        q = tl.load(q_ptr + row64 * c + j)
        s += tl.where(p > 0.0, p * tl.log(p / q), 0.0)
    tl.store(out_ptr + row, s)


def solve(P, Q, out, N, C):
    kl_naive_kernel[(N,)](P, Q, out, N, C)
