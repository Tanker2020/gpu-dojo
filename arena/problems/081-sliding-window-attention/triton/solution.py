import math

import triton
import triton.language as tl


@triton.jit
def window_attention_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S, d, W, scale,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    head = tl.program_id(1)
    q0 = pid_m * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < S
    mask_d = offs_d < d
    base = head.to(tl.int64) * S * d
    q = tl.load(q_ptr + base + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    hi = tl.minimum(S, q0 + BLOCK_M)
    start0 = (tl.maximum(q0 - W + 1, 0) // BLOCK_N) * BLOCK_N
    ntiles = tl.cdiv(hi - start0, BLOCK_N)
    for ti in range(0, ntiles):
        start = start0 + ti * BLOCK_N
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        k = tl.load(k_ptr + base + offs_d[:, None] + offs_n[None, :].to(tl.int64) * d,
                    mask=mask_d[:, None] & mask_n[None, :], other=0.0)
        qk = tl.dot(q, k, input_precision="ieee") * scale
        first = offs_m[:, None] - W + 1
        visible = ((offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first)
                   & mask_n[None, :])
        qk = tl.where(visible, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        seen = m_new > -float("inf")
        alpha = tl.where(seen, tl.exp(m_i - m_new), 1.0)
        p = tl.where(seen[:, None], tl.exp(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_ptr + base + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc += tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    denom = tl.where(l_i > 0.0, l_i, 1.0)
    acc = acc / denom[:, None]
    tl.store(o_ptr + base + offs_m[:, None].to(tl.int64) * d + offs_d[None, :], acc,
             mask=mask_m[:, None] & mask_d[None, :])


def solve(Q, K, V, output, H, S, d, W):
    BLOCK_M, BLOCK_N = 32, 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    stages = 2 if d <= 64 else 1
    grid = (triton.cdiv(S, BLOCK_M), H)
    window_attention_kernel[grid](Q, K, V, output, S, d, W, scale,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                                  num_warps=4, num_stages=stages)
