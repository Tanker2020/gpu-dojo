# This naive version is slower because it uses small 32-element blocks for the
# two-pass mean/variance and normalization, so each group needs many more loop
# iterations than the solution's 1024-element blocks.
import triton
import triton.language as tl


@triton.jit
def group_norm_naive_kernel(x_ptr, gamma_ptr, beta_ptr, y_ptr, c, s, g, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // g
    grp = pid % g
    cpg = c // g
    gs = cpg * s
    base = (n.to(tl.int64) * c + grp.to(tl.int64) * cpg) * s
    c0 = grp * cpg
    lanes = tl.arange(0, BLOCK)
    s1 = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, gs, BLOCK):
        i = off + lanes
        mask = i < gs
        v = tl.load(x_ptr + base + i, mask=mask, other=0.0)
        s1 += tl.where(mask, v, 0.0)
    mean = tl.sum(s1, axis=0) / gs
    q = tl.zeros((BLOCK,), tl.float32)
    for off in range(0, gs, BLOCK):
        i = off + lanes
        mask = i < gs
        v = tl.load(x_ptr + base + i, mask=mask, other=0.0)
        d = v - mean
        q += tl.where(mask, d * d, 0.0)
    rstd = tl.rsqrt(tl.sum(q, axis=0) / gs + eps)
    for off in range(0, gs, BLOCK):
        i = off + lanes
        mask = i < gs
        v = tl.load(x_ptr + base + i, mask=mask, other=0.0)
        ch = c0 + i // s
        gv = tl.load(gamma_ptr + ch, mask=mask, other=0.0)
        bv = tl.load(beta_ptr + ch, mask=mask, other=0.0)
        tl.store(y_ptr + base + i, (v - mean) * rstd * gv + bv, mask=mask)


def solve(x, gamma, beta, y, N, C, S, G, eps):
    group_norm_naive_kernel[(N * G,)](x, gamma, beta, y, C, S, G, eps, BLOCK=32)
