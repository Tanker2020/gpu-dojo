# This naive version is slower because each output lane runs a serial fp32 dot
# product, reading A and B element by element with no tensor-core tl.dot and no
# tile reuse.
import triton
import triton.language as tl


@triton.jit
def hgemm_naive_kernel(a_ptr, b_ptr, c_ptr, total, n, k, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    row = idx // n
    col = idx % n
    acc = tl.zeros((BLOCK,), tl.float32)
    for kk in range(0, k):
        a = tl.load(a_ptr + row.to(tl.int64) * k + kk, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + kk * n + col.to(tl.int64), mask=mask, other=0.0).to(tl.float32)
        acc += a * b
    tl.store(c_ptr + idx.to(tl.int64), acc.to(tl.float16), mask=mask)


def solve(A, B, C, M, N, K):
    BLOCK = 128
    total = M * N
    hgemm_naive_kernel[(triton.cdiv(total, BLOCK),)](A, B, C, total, N, K, BLOCK=BLOCK)
