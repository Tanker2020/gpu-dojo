import math

import triton
import triton.language as tl


@triton.jit
def gqa_kernel(q_ptr, k_ptr, v_ptr, o_ptr, Hq, Hkv, Sq, Skv, d, scale,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // Hq
    h = bh % Hq
    g = Hq // Hkv
    kh = h // g
    qbase = (b * Hq + h).to(tl.int64) * Sq * d
    kvbase = (b * Hkv + kh).to(tl.int64) * Skv * d

    q0 = pid_m * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < Sq
    mask_d = offs_d < d
    q = tl.load(q_ptr + qbase + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    n_i = Skv - Sq + offs_m + 1
    jend = tl.minimum(Skv, Skv - Sq + q0 + BLOCK_M)
    for start in range(0, jend, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < Skv
        k = tl.load(k_ptr + kvbase + offs_d[:, None] + offs_n[None, :].to(tl.int64) * d,
                    mask=mask_d[:, None] & mask_n[None, :], other=0.0)
        qk = tl.dot(q, k, input_precision="ieee") * scale
        visible = (offs_n[None, :] < n_i[:, None]) & mask_n[None, :]
        qk = tl.where(visible, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_ptr + kvbase + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        acc += tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + qbase + offs_m[:, None].to(tl.int64) * d + offs_d[None, :], acc,
             mask=mask_m[:, None] & mask_d[None, :])


def solve(Q, K, V, output, B, Hq, Hkv, Sq, Skv, d):
    BLOCK_M, BLOCK_N = 32, 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    stages = 2 if d <= 64 else 1
    grid = (triton.cdiv(Sq, BLOCK_M), B * Hq)
    gqa_kernel[grid](Q, K, V, output, Hq, Hkv, Sq, Skv, d, scale,
                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                     num_warps=4, num_stages=stages)
