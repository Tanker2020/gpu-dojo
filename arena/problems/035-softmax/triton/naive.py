# This naive version is slower because one program (one CTA) does the three
# passes over the whole array. It is stable, but the array is streamed through
# one SM and there is no multi-block reduction.
import triton
import triton.language as tl


@triton.jit
def softmax_one_block_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    for start in range(0, n, BLOCK):
        idx = start + lanes
        v = tl.load(x_ptr + idx.to(tl.int64), mask=idx < n, other=-float("inf"))
        best = tl.maximum(best, v)
    mx = tl.max(best, axis=0)
    sums = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, n, BLOCK):
        idx = start + lanes
        mask = idx < n
        v = tl.load(x_ptr + idx.to(tl.int64), mask=mask, other=-float("inf"))
        e = tl.exp(v - mx)
        sums += tl.where(mask, e, 0.0)
    total = tl.sum(sums, axis=0)
    for start in range(0, n, BLOCK):
        idx = start + lanes
        mask = idx < n
        v = tl.load(x_ptr + idx.to(tl.int64), mask=mask, other=-float("inf"))
        tl.store(out_ptr + idx.to(tl.int64), tl.exp(v - mx) / total, mask=mask)


def solve(inp, out, N):
    softmax_one_block_kernel[(1,)](inp, out, N, BLOCK=512)
