# This naive version is slower because one program owns one (head, query):
# it re-reads the visible part of K and V for every query instead of sharing
# them across the solution's 32-query tile, walks 16 keys per step, and forms
# each score with an elementwise reduction instead of tl.dot.
import triton
import triton.language as tl


@triton.jit
def window_naive_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S, d, W, scale,
                        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    head = tl.program_id(1)
    base = head.to(tl.int64) * S * d
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < d
    q = tl.load(q_ptr + base + i.to(tl.int64) * d + offs_d, mask=mask_d, other=0.0)
    lo = tl.maximum(0, i - W + 1)
    start0 = (lo // BLOCK_N) * BLOCK_N
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], tl.float32)
    for start in range(start0, i + 1, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = (offs_n <= i) & (offs_n >= lo)
        k = tl.load(k_ptr + base + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        qk = tl.sum(k * q[None, :], axis=1) * scale
        qk = tl.where(mask_n, qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptr + base + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    tl.store(o_ptr + base + i.to(tl.int64) * d + offs_d, acc / l_i, mask=mask_d)


def solve(Q, K, V, output, H, S, d, W):
    BLOCK_N = 16
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    window_naive_kernel[(S, H)](Q, K, V, output, S, d, W, scale,
                                BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
