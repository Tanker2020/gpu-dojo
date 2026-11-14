# This naive version is slower because one program owns one row and makes three
# scalar passes over it; neighbouring programs read addresses N floats apart,
# and only M programs exist.
import triton
import triton.language as tl


@triton.jit
def log_softmax_naive_kernel(x_ptr, out_ptr, m, n):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    mx = tl.load(x_ptr + row64 * n)
    for j in range(1, n):
        v = tl.load(x_ptr + row64 * n + j)
        mx = tl.maximum(mx, v)
    s = 0.0
    for j in range(0, n):
        s += tl.exp(tl.load(x_ptr + row64 * n + j) - mx)
    lse = mx + tl.log(s)
    for j in range(0, n):
        tl.store(out_ptr + row64 * n + j, tl.load(x_ptr + row64 * n + j) - lse)


def solve(inp, out, M, N):
    log_softmax_naive_kernel[(M,)](inp, out, M, N)
