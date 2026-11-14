import triton
import triton.language as tl


@triton.jit
def log_softmax_kernel(x_ptr, out_ptr, m, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    for start in range(0, n, BLOCK):
        j = start + lanes
        v = tl.load(x_ptr + row64 * n + j, mask=j < n, other=-float("inf"))
        best = tl.maximum(best, v)
    mx = tl.max(best, axis=0)
    s = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, n, BLOCK):
        j = start + lanes
        v = tl.load(x_ptr + row64 * n + j, mask=j < n, other=-float("inf"))
        s += tl.where(j < n, tl.exp(v - mx), 0.0)
    lse = mx + tl.log(tl.sum(s, axis=0))
    for start in range(0, n, BLOCK):
        j = start + lanes
        mask = j < n
        v = tl.load(x_ptr + row64 * n + j, mask=mask, other=0.0)
        tl.store(out_ptr + row64 * n + j, v - lse, mask=mask)


def solve(inp, out, M, N):
    BLOCK = 1024
    log_softmax_kernel[(M,)](inp, out, M, N, BLOCK=BLOCK)
