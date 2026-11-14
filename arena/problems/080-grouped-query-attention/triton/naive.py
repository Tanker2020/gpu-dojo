# This naive version is slower because one program owns one (batch, query
# head, query) and walks the shared K/V head one key at a time: K and V are
# re-read for every query instead of shared across the solution's 32-query
# tile, and each score uses an elementwise reduction instead of tl.dot.
import triton
import triton.language as tl


@triton.jit
def gqa_naive_kernel(q_ptr, k_ptr, v_ptr, o_ptr, Hq, Hkv, Sq, Skv, d, scale,
                     BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // Hq
    h = bh % Hq
    g = Hq // Hkv
    kh = h // g
    qbase = (b * Hq + h).to(tl.int64) * Sq * d
    kvbase = (b * Hkv + kh).to(tl.int64) * Skv * d
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < d
    q = tl.load(q_ptr + qbase + i.to(tl.int64) * d + offs_d, mask=mask_d, other=0.0)
    n_i = Skv - Sq + i + 1
    hi = tl.minimum(Skv, n_i)
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], tl.float32)
    for start in range(0, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < hi
        k = tl.load(k_ptr + kvbase + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        qk = tl.sum(k * q[None, :], axis=1) * scale
        qk = tl.where(mask_n, qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptr + kvbase + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    tl.store(o_ptr + qbase + i.to(tl.int64) * d + offs_d, acc / l_i, mask=mask_d)


def solve(Q, K, V, output, B, Hq, Hkv, Sq, Skv, d):
    BLOCK_N = 1
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    gqa_naive_kernel[(Sq, B * Hq)](Q, K, V, output, Hq, Hkv, Sq, Skv, d, scale,
                                   BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D)
