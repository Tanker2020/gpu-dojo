import math

import triton
import triton.language as tl


@triton.jit
def flash_kernel(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, S, causal, scale,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    q0 = pid * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask_m = offs_m < S
    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * D + offs_d[None, :],
                mask=mask_m[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    jend = S
    if causal != 0:
        jend = tl.minimum(S, q0 + BLOCK_M)

    for start in range(0, jend, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        k = tl.load(k_ptr + offs_d[:, None] + offs_n[None, :].to(tl.int64) * D,
                    mask=mask_n[None, :], other=0.0)
        qk = tl.dot(q, k, input_precision="ieee") * scale
        if causal != 0:
            qk = tl.where(offs_n[None, :] <= offs_m[:, None], qk, -float("inf"))
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_ptr + offs_n[:, None].to(tl.int64) * D + offs_d[None, :],
                    mask=mask_n[:, None], other=0.0)
        acc += tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + offs_m[:, None].to(tl.int64) * D + offs_d[None, :], acc,
             mask=mask_m[:, None])
    lse = m_i + tl.log(l_i)
    tl.store(lse_ptr + offs_m, lse, mask=mask_m)


def solve(Q, K, V, output, lse, S, causal):
    BLOCK_M, BLOCK_N, D = 64, 32, 64
    scale = D ** -0.5
    grid = (triton.cdiv(S, BLOCK_M),)
    flash_kernel[grid](Q, K, V, output, lse, S, causal, scale,
                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=D,
                       num_warps=4, num_stages=2)
