import triton
import triton.language as tl


@triton.jit
def adamw_kernel(grad_ptr, param_ptr, m_ptr, v_ptr, n, lr, b1, b2, eps, wd, ibc1, ibc2,
                 BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    g = tl.load(grad_ptr + i, mask=mask, other=0.0)
    mi = b1 * tl.load(m_ptr + i, mask=mask, other=0.0) + (1.0 - b1) * g
    vi = b2 * tl.load(v_ptr + i, mask=mask, other=0.0) + (1.0 - b2) * g * g
    p = tl.load(param_ptr + i, mask=mask, other=0.0)
    p_new = p - lr * (mi * ibc1 / (tl.sqrt(vi * ibc2) + eps) + wd * p)
    tl.store(param_ptr + i, p_new, mask=mask)
    tl.store(m_ptr + i, mi, mask=mask)
    tl.store(v_ptr + i, vi, mask=mask)


def solve(grad, param, m, v, N, step, lr, beta1, beta2, eps, wd):
    ibc1 = 1.0 / (1.0 - beta1 ** step)
    ibc2 = 1.0 / (1.0 - beta2 ** step)
    BLOCK = 1024
    adamw_kernel[(triton.cdiv(N, BLOCK),)](grad, param, m, v, N, lr, beta1, beta2, eps, wd,
                                           ibc1, ibc2, BLOCK=BLOCK)
