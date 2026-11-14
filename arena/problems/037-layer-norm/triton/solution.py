import triton
import triton.language as tl


@triton.jit
def layer_norm_kernel(x_ptr, gamma_ptr, beta_ptr, out_ptr, m, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    s = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, n, BLOCK):
        j = start + lanes
        v = tl.load(x_ptr + row64 * n + j, mask=j < n, other=0.0)
        s += v
    mean = tl.sum(s, axis=0) / n
    q = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, n, BLOCK):
        j = start + lanes
        v = tl.load(x_ptr + row64 * n + j, mask=j < n, other=0.0)
        d = v - mean
        q += tl.where(j < n, d * d, 0.0)
    rstd = tl.rsqrt(tl.sum(q, axis=0) / n + eps)
    for start in range(0, n, BLOCK):
        j = start + lanes
        mask = j < n
        v = tl.load(x_ptr + row64 * n + j, mask=mask, other=0.0)
        g = tl.load(gamma_ptr + j, mask=mask, other=0.0)
        b = tl.load(beta_ptr + j, mask=mask, other=0.0)
        tl.store(out_ptr + row64 * n + j, (v - mean) * rstd * g + b, mask=mask)


def solve(inp, gamma, beta, out, M, N, eps):
    BLOCK = 1024
    layer_norm_kernel[(M,)](inp, gamma, beta, out, M, N, eps, BLOCK=BLOCK)
