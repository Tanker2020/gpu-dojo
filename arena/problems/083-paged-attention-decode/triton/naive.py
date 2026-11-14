# This naive version is slower because one program owns one (batch, head) and
# walks the sequence one token at a time: each step follows the block table,
# loads K one coordinate at a time for the score, and gathers a single V row
# with vector loads, so the page tile is never reused and only B*H programs
# run.
import triton
import triton.language as tl


@triton.jit
def paged_naive_kernel(q_ptr, k_ptr, v_ptr, block_table_ptr, seq_lens_ptr, o_ptr,
                       H, d, page_size, max_pages, scale, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H
    n = tl.load(seq_lens_ptr + b)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < d
    bt = block_table_ptr + b.to(tl.int64) * max_pages
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], tl.float32)
    for t in range(0, n):
        page = tl.load(bt + t // page_size)
        slot = t % page_size
        row = page.to(tl.int64) * page_size + slot
        off = (row * H + h) * d
        qk = 0.0
        for c in range(0, d):
            qk += tl.load(q_ptr + pid.to(tl.int64) * d + c) * tl.load(k_ptr + off + c)
        qk *= scale
        m_new = tl.maximum(m_i, qk)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_i = l_i * alpha + p
        v = tl.load(v_ptr + off + offs_d, mask=mask_d, other=0.0)
        acc = acc * alpha + p * v
        m_i = m_new
    tl.store(o_ptr + pid.to(tl.int64) * d + offs_d, acc / l_i, mask=mask_d)


def solve(Q, K_cache, V_cache, block_table, seq_lens, output,
          B, H, d, page_size, max_pages, num_pages):
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    paged_naive_kernel[(B * H,)](Q, K_cache, V_cache, block_table, seq_lens, output,
                                 H, d, page_size, max_pages, scale,
                                 BLOCK_D=BLOCK_D)
