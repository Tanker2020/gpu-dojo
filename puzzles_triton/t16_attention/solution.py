# Puzzle T16 - Attention (reference solution)
#
# O = softmax(Q K^T / sqrt(d)) V, one program per block of BLOCK_M query rows. The
# program walks over K and V in blocks of BLOCK_N and keeps the online softmax:
# m_i is the largest score seen so far, l_i the sum of exp(score - m_i), and acc the
# rescaled sum of exp(score - m_i) * V. When a new block raises the maximum, alpha
# rescales the old sum and acc before the new block is added. The full score matrix
# never exists in memory, and every exponent is <= 0.
import triton
import triton.language as tl


@triton.jit
def attention_kernel(out_ptr, q_ptr, k_ptr, v_ptr, n, d, scale,
                     stride_qm, stride_qd, stride_km, stride_kd,
                     stride_vm, stride_vd, stride_om, stride_od,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    q = tl.load(q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=(offs_m[:, None] < n) & (offs_d[None, :] < d), other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    for start in range(0, n, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        k = tl.load(k_ptr + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_km,
                    mask=(offs_d[:, None] < d) & (offs_n[None, :] < n), other=0.0)
        qk = tl.dot(q, k, input_precision="ieee") * scale
        qk = tl.where(offs_n[None, :] < n, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_ptr + offs_n[:, None] * stride_vm + offs_d[None, :] * stride_vd,
                    mask=(offs_n[:, None] < n) & (offs_d[None, :] < d), other=0.0)
        acc += tl.dot(p, v, input_precision="ieee")
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, acc,
             mask=(offs_m[:, None] < n) & (offs_d[None, :] < d))


def attention(out, q, k, v, seq_len, head_dim):
    BLOCK_M, BLOCK_N = 16, 64
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))
    scale = 1.0 / (head_dim ** 0.5)
    grid = (triton.cdiv(seq_len, BLOCK_M),)
    attention_kernel[grid](out, q, k, v, seq_len, head_dim, scale,
                           q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                           v.stride(0), v.stride(1), out.stride(0), out.stride(1),
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                           num_warps=4, num_stages=3)
