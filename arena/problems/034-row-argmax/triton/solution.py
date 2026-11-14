import triton
import triton.language as tl


@triton.jit
def row_argmax_kernel(input_ptr, out_ptr, m, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    best_idx = tl.full((BLOCK,), 0x7FFFFFFF, tl.int32)
    row64 = row.to(tl.int64)
    for start in range(0, n, BLOCK):
        j = start + lanes
        mask = j < n
        v = tl.load(input_ptr + row64 * n + j, mask=mask, other=-float("inf"))
        better = (v > best) | ((v == best) & (j < best_idx))
        best = tl.where(better, v, best)
        best_idx = tl.where(better, j, best_idx)
    m = tl.max(best, axis=0)
    res = tl.min(tl.where(best == m, best_idx, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr + row, res)


def solve(inp, out, M, N):
    BLOCK = 1024
    row_argmax_kernel[(M,)](inp, out, M, N, BLOCK=BLOCK)
