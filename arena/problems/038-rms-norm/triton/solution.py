import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(x_ptr, gamma_ptr, out_ptr, m, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    s = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, n, BLOCK):
        j = start + lanes
        v = tl.load(x_ptr + row64 * n + j, mask=j < n, other=0.0)
        s += v * v
    rstd = tl.rsqrt(tl.sum(s, axis=0) / n + eps)
    for start in range(0, n, BLOCK):
        j = start + lanes
        mask = j < n
        v = tl.load(x_ptr + row64 * n + j, mask=mask, other=0.0)
        g = tl.load(gamma_ptr + j, mask=mask, other=0.0)
        tl.store(out_ptr + row64 * n + j, v * rstd * g, mask=mask)


def solve(inp, gamma, out, M, N, eps):
    BLOCK = 1024
    rms_norm_kernel[(M,)](inp, gamma, out, M, N, eps, BLOCK=BLOCK)
