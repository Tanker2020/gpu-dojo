"""One fused AdamW step (decoupled weight decay).

grad is input; param, m and v are in/out float32 tensors of N elements.
step, lr, beta1, beta2, eps and wd are Python numbers. Compute the bias
corrections once on the host in double. N <= 24,000,001 in tests.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def adamw_kernel(grad_ptr, param_ptr, m_ptr, v_ptr, n, lr, b1, b2, eps, wd, ibc1, ibc2,
                 BLOCK: tl.constexpr):
    # TODO: update m, v and param in one masked pass. Decay uses the parameter
    # value from before the update.
    pass


def solve(grad, param, m, v, N, step, lr, beta1, beta2, eps, wd):
    ibc1 = 1.0 / (1.0 - beta1 ** step)
    ibc2 = 1.0 / (1.0 - beta2 ** step)
    BLOCK = 1024
    adamw_kernel[(triton.cdiv(N, BLOCK),)](grad, param, m, v, N, lr, beta1, beta2, eps, wd,
                                           ibc1, ibc2, BLOCK=BLOCK)
