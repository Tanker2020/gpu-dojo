# This naive version is slower because one program owns one row and walks it
# with a scalar load per element. Neighbouring programs read addresses N floats
# apart, and there is no block-level vectorisation of the row.
import triton
import triton.language as tl


@triton.jit
def gemv_naive_kernel(a_ptr, x_ptr, y_ptr, m, n):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    acc = 0.0
    for j in range(0, n):
        acc += tl.load(a_ptr + row64 * n + j) * tl.load(x_ptr + j)
    tl.store(y_ptr + row, acc)


def solve(A, x, y, M, N):
    gemv_naive_kernel[(M,)](A, x, y, M, N)
