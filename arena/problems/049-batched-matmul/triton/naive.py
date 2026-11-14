# This naive version is slower because each output lane performs its own serial
# dot product over K, reloading A and B from global memory for each term. It
# does not use tl.dot or reuse tiles across outputs.
import triton
import triton.language as tl


@triton.jit
def bmm_naive_kernel(a_ptr, b_ptr, c_ptr, total, m, n, k, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    z = idx // (m * n)
    rem = idx % (m * n)
    row = rem // n
    col = rem % n
    acc = tl.zeros((BLOCK,), tl.float32)
    for kk in range(0, k):
        a = tl.load(a_ptr + z.to(tl.int64) * m * k + row.to(tl.int64) * k + kk, mask=mask, other=0.0)
        b = tl.load(b_ptr + z.to(tl.int64) * k * n + kk * n + col.to(tl.int64), mask=mask, other=0.0)
        acc += a * b
    tl.store(c_ptr + idx.to(tl.int64), acc, mask=mask)


def solve(A, B, C, batch, M, N, K):
    BLOCK = 128
    total = batch * M * N
    bmm_naive_kernel[(triton.cdiv(total, BLOCK),)](A, B, C, total, M, N, K, BLOCK=BLOCK)
