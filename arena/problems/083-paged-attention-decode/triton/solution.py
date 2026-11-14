import math

import triton
import triton.language as tl


@triton.jit
def paged_attention_kernel(q_ptr, k_ptr, v_ptr, block_table_ptr, seq_lens_ptr, o_ptr,
                           H, d, page_size, max_pages, scale,
                           BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    n = tl.load(seq_lens_ptr + b)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < d
    q = tl.load(q_ptr + pid.to(tl.int64) * d + offs_d, mask=mask_d, other=0.0)
    bt = block_table_ptr + b.to(tl.int64) * max_pages

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], tl.float32)
    for start in range(0, n, BLOCK_N):
        tok = start + tl.arange(0, BLOCK_N)
        mask_t = tok < n
        page_idx = tok // page_size
        slot = tok % page_size
        page = tl.load(bt + page_idx, mask=mask_t, other=0)
        row = page.to(tl.int64) * page_size + slot.to(tl.int64)
        off = (row * H + h) * d
        k = tl.load(k_ptr + off[:, None] + offs_d[None, :],
                    mask=mask_t[:, None] & mask_d[None, :], other=0.0)
        qk = tl.sum(q[None, :] * k, axis=1) * scale
        qk = tl.where(mask_t, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(mask_t, tl.exp(qk - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptr + off[:, None] + offs_d[None, :],
                    mask=mask_t[:, None] & mask_d[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    acc = acc / l_i
    tl.store(o_ptr + pid.to(tl.int64) * d + offs_d, acc, mask=mask_d)


def solve(Q, K_cache, V_cache, block_table, seq_lens, output,
          B, H, d, page_size, max_pages, num_pages):
    BLOCK_N = 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    grid = (B * H,)
    paged_attention_kernel[grid](Q, K_cache, V_cache, block_table, seq_lens, output,
                                 H, d, page_size, max_pages, scale,
                                 BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                                 num_warps=4, num_stages=2)
