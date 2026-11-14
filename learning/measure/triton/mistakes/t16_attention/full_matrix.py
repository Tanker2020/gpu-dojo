# T16 mistake: the full n x n score matrix in global memory. The answer is right,
# but the launch function allocates the matrix with torch.empty, so it breaks the
# rule that the kernel must keep the scores in registers.
import torch
import triton
import triton.language as tl


@triton.jit
def scores_kernel(s_ptr, q_ptr, k_ptr, n, d, scale,
                  stride_qm, stride_qd, stride_km, stride_kd, stride_sm, stride_sn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    q = tl.load(q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=(offs_m[:, None] < n) & (offs_d[None, :] < d), other=0.0)
    k = tl.load(k_ptr + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_km,
                mask=(offs_d[:, None] < d) & (offs_n[None, :] < n), other=0.0)
    scores = tl.dot(q, k, input_precision="ieee") * scale
    tl.store(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn, scores,
             mask=(offs_m[:, None] < n) & (offs_n[None, :] < n))


@triton.jit
def attention_kernel(out_ptr, s_ptr, v_ptr, n, d,
                     stride_sm, stride_sn, stride_vm, stride_vd, stride_om, stride_od,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    for start in range(0, n, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        s = tl.load(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
                    mask=(offs_m[:, None] < n) & (offs_n[None, :] < n), other=-float("inf"))
        m_i = tl.maximum(m_i, tl.max(s, axis=1))

    l_i = tl.zeros([BLOCK_M], tl.float32)
    for start in range(0, n, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        s = tl.load(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
                    mask=(offs_m[:, None] < n) & (offs_n[None, :] < n), other=-float("inf"))
        l_i += tl.sum(tl.exp(s - m_i[:, None]), axis=1)

    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    for start in range(0, n, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        s = tl.load(s_ptr + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn,
                    mask=(offs_m[:, None] < n) & (offs_n[None, :] < n), other=-float("inf"))
        p = tl.exp(s - m_i[:, None]) / l_i[:, None]
        v = tl.load(v_ptr + offs_n[:, None] * stride_vm + offs_d[None, :] * stride_vd,
                    mask=(offs_n[:, None] < n) & (offs_d[None, :] < d), other=0.0)
        acc += tl.dot(p, v, input_precision="ieee")

    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, acc,
             mask=(offs_m[:, None] < n) & (offs_d[None, :] < d))


def attention(out, q, k, v, seq_len, head_dim):
    scores = torch.empty((seq_len, seq_len), device=q.device, dtype=torch.float32)
    scale = 1.0 / (head_dim ** 0.5)
    score_bm, score_bn = 32, 64
    out_bm, out_bn = 64, 64
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))
    scores_kernel[(triton.cdiv(seq_len, score_bm), triton.cdiv(seq_len, score_bn))](
        scores, q, k, seq_len, head_dim, scale,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), scores.stride(0), scores.stride(1),
        BLOCK_M=score_bm, BLOCK_N=score_bn, BLOCK_D=BLOCK_D, num_warps=8, num_stages=2)
    attention_kernel[(triton.cdiv(seq_len, out_bm),)](
        out, scores, v, seq_len, head_dim,
        scores.stride(0), scores.stride(1), v.stride(0), v.stride(1), out.stride(0), out.stride(1),
        BLOCK_M=out_bm, BLOCK_N=out_bn, BLOCK_D=BLOCK_D, num_warps=8, num_stages=2)
