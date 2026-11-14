# This naive version is slower because one program owns one query: it re-reads
# all of K and V for every query instead of sharing them across the solution's
# 64-query tile, and it forms each score with an elementwise reduction instead
# of tl.dot. Online softmax keeps it stable for the huge-score tests.
import triton
import triton.language as tl


@triton.jit
def flash_naive_kernel(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, S, causal, scale,
                       BLOCK_N: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + i.to(tl.int64) * D + offs_d)
    hi = S
    if causal != 0:
        hi = i + 1
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([D], tl.float32)
    for start in range(0, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < hi
        k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)
        qk = tl.sum(k * q[None, :], axis=1) * scale
        qk = tl.where(mask_n, qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptr + offs_n[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    tl.store(o_ptr + i.to(tl.int64) * D + offs_d, acc / l_i)
    tl.store(lse_ptr + i, m_i + tl.log(l_i))


def solve(Q, K, V, output, lse, S, causal):
    BLOCK_N = 32
    D = 64
    scale = D ** -0.5
    flash_naive_kernel[(S,)](Q, K, V, output, lse, S, causal, scale,
                             BLOCK_N=BLOCK_N, D=D)
