import triton
import triton.language as tl


@triton.jit
def fused_rmsnorm_kernel(x_ptr, res_ptr, w_ptr, sum_ptr, out_ptr, n, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, n, BLOCK):
        j = off + lanes
        mask = j < n
        s = tl.load(x_ptr + row64 * n + j, mask=mask, other=0.0) + tl.load(res_ptr + row64 * n + j, mask=mask, other=0.0)
        tl.store(sum_ptr + row64 * n + j, s, mask=mask)
        acc += tl.where(mask, s * s, 0.0)
    rstd = tl.rsqrt(tl.sum(acc, axis=0) / n + eps)
    for off in range(0, n, BLOCK):
        j = off + lanes
        mask = j < n
        s = tl.load(sum_ptr + row64 * n + j, mask=mask, other=0.0)
        g = tl.load(w_ptr + j, mask=mask, other=0.0)
        tl.store(out_ptr + row64 * n + j, s * rstd * g, mask=mask)


def solve(x, residual, weight, sum_out, out, M, N, eps):
    BLOCK = 1024
    fused_rmsnorm_kernel[(M,)](x, residual, weight, sum_out, out, N, eps, BLOCK=BLOCK)
