# This naive version is slower because one program owns one column and walks
# all N rows three times with scalar loads. With C=128 only 128 programs exist,
# so nearly the whole GPU is idle.
import triton
import triton.language as tl


@triton.jit
def batch_norm_naive_kernel(x_ptr, gamma_ptr, beta_ptr, out_ptr, n, c, eps):
    col = tl.program_id(0)
    s = 0.0
    for row in range(0, n):
        s += tl.load(x_ptr + row.to(tl.int64) * c + col)
    mean = s / n
    q = 0.0
    for row in range(0, n):
        d = tl.load(x_ptr + row.to(tl.int64) * c + col) - mean
        q += d * d
    scale = tl.load(gamma_ptr + col) * tl.rsqrt(q / n + eps)
    beta = tl.load(beta_ptr + col)
    for row in range(0, n):
        v = tl.load(x_ptr + row.to(tl.int64) * c + col)
        tl.store(out_ptr + row.to(tl.int64) * c + col, (v - mean) * scale + beta)


def solve(inp, gamma, beta, out, N, C, eps):
    batch_norm_naive_kernel[(C,)](inp, gamma, beta, out, N, C, eps)
