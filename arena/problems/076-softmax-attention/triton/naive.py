# This naive version is slower because one program owns one query: it re-reads
# all of K and V for every query instead of sharing them across the solution's
# 32-query tile, and it forms each score with an elementwise reduction instead
# of tl.dot.
import triton
import triton.language as tl


@triton.jit
def attention_naive_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, N, d, scale,
                           BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < d
    q = tl.load(q_ptr + i.to(tl.int64) * d + offs_d, mask=mask_d, other=0.0)
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], tl.float32)
    for start in range(0, N, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        qk = tl.sum(k * q[None, :], axis=1) * scale
        qk = tl.where(mask_n, qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    tl.store(o_ptr + i.to(tl.int64) * d + offs_d, acc / l_i, mask=mask_d)


def solve(Q, K, V, output, M, N, d):
    BLOCK_N = 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    attention_naive_kernel[(M,)](Q, K, V, output, M, N, d, scale,
                                 BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
