import triton
import triton.language as tl


@triton.jit
def gemv_kernel(a_ptr, x_ptr, y_ptr, m, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = 0.0
    row64 = row.to(tl.int64)
    for start in range(0, n, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n
        a = tl.load(a_ptr + row64 * n + cols, mask=mask, other=0.0)
        x = tl.load(x_ptr + cols, mask=mask, other=0.0)
        acc += tl.sum(a * x, axis=0)
    tl.store(y_ptr + row, acc)


def solve(A, x, y, M, N):
    BLOCK = 1024
    gemv_kernel[(M,)](A, x, y, M, N, BLOCK=BLOCK)
