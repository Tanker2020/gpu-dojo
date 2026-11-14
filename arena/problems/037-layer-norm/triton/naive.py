# This naive version is slower because one program owns one row and makes three
# scalar passes over it (mean, centred squares, write). Neighbouring programs
# read addresses N floats apart, and only M programs exist.
import triton
import triton.language as tl


@triton.jit
def layer_norm_naive_kernel(x_ptr, gamma_ptr, beta_ptr, out_ptr, m, n, eps):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    s = 0.0
    for j in range(0, n):
        s += tl.load(x_ptr + row64 * n + j)
    mean = s / n
    q = 0.0
    for j in range(0, n):
        d = tl.load(x_ptr + row64 * n + j) - mean
        q += d * d
    rstd = tl.rsqrt(q / n + eps)
    for j in range(0, n):
        v = tl.load(x_ptr + row64 * n + j)
        g = tl.load(gamma_ptr + j)
        b = tl.load(beta_ptr + j)
        tl.store(out_ptr + row64 * n + j, (v - mean) * rstd * g + b)


def solve(inp, gamma, beta, out, M, N, eps):
    layer_norm_naive_kernel[(M,)](inp, gamma, beta, out, M, N, eps)
