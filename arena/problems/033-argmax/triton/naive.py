# This naive version is slower because one program (one CTA) scans the whole
# array with a strided loop, so only one SM is used. The solution splits the
# array across programs and reduces partial maxima.
import triton
import triton.language as tl


@triton.jit
def argmax_one_block_kernel(input_ptr, out_ptr, n, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    best_idx = tl.full((BLOCK,), 0x7FFFFFFF, tl.int32)
    for start in range(0, n, BLOCK):
        idx = start + lanes
        mask = idx < n
        v = tl.load(input_ptr + idx.to(tl.int64), mask=mask, other=-float("inf"))
        better = (v > best) | ((v == best) & (idx < best_idx))
        best = tl.where(better, v, best)
        best_idx = tl.where(better, idx, best_idx)
    value = tl.max(best, axis=0)
    res = tl.min(tl.where(best == value, best_idx, 0x7FFFFFFF), axis=0)
    tl.store(out_ptr, res)


def solve(inp, output, N):
    argmax_one_block_kernel[(1,)](inp, output, N, BLOCK=1024)
