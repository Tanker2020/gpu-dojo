# This naive version is slower because one program owns one row and walks it
# with scalar loads; only M programs exist and neighbouring programs read
# addresses N floats apart.
import triton
import triton.language as tl


@triton.jit
def rms_norm_naive_kernel(x_ptr, gamma_ptr, out_ptr, m, n, eps):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    s = 0.0
    for j in range(0, n):
        v = tl.load(x_ptr + row64 * n + j)
        s += v * v
    rstd = tl.rsqrt(s / n + eps)
    for j in range(0, n):
        v = tl.load(x_ptr + row64 * n + j)
        g = tl.load(gamma_ptr + j)
        tl.store(out_ptr + row64 * n + j, v * rstd * g)


def solve(inp, gamma, out, M, N, eps):
    rms_norm_naive_kernel[(M,)](inp, gamma, out, M, N, eps)
