# This naive version is slower because one program owns one row and walks it
# with a scalar load per element. Neighbouring programs read addresses N floats
# apart, and only M programs exist.
import triton
import triton.language as tl


@triton.jit
def row_argmax_naive_kernel(input_ptr, out_ptr, m, n):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    best = tl.load(input_ptr + row64 * n)
    best_idx = 0
    for j in range(1, n):
        v = tl.load(input_ptr + row64 * n + j)
        better = (v > best) | ((v == best) & (j < best_idx))
        best = tl.where(better, v, best)
        best_idx = tl.where(better, j, best_idx)
    tl.store(out_ptr + row, best_idx)


def solve(inp, out, M, N):
    row_argmax_naive_kernel[(M,)](inp, out, M, N)
