"""Backward pass of non-causal single-head scaled dot-product attention.

Q (M, d), K (N, d), V (N, dv) and dO (M, dv) are float32 row-major and must not
be modified; dQ (M, d), dK (N, d) and dV (N, dv) start uninitialized and every
element must be written.  1 <= M, N <= 8,192 and 1 <= d, dv <= 64.

    S = scale * Q K^T,  P = softmax_rows(S),  dV = P^T dO,  dP = dO V^T
    delta_i = sum_j P_ij dP_ij,  dS = P * (dP - delta)
    dQ = scale * dS K,  dK = scale * dS^T Q,  scale = d ** -0.5

The M x N matrices are never materialized.  Per-row log-sum-exp values are saved
once, then every tile of P and dS is rebuilt from Q, K, V, dO and two numbers per
query row.  Four kernels, each output row owned by exactly one program, so there
are no atomics and the result is deterministic:
  1. one program per 64 query rows: online max/sum over 64-key tiles -> lse[M];
  2. one program per 64 query rows: rebuild P, form dP = dO V^T and the row sum
     of P * dP -> delta[M];
  3. one program per 64 query rows: rebuild P and dP, accumulate dQ;
  4. one program per 32 keys: walk 64-query tiles, accumulate dV and dK.
The last kernel uses 32-key tiles (the others 64) so that the six 64 x 64 tiles
live at once stay inside the shared-memory budget.

Rules: the answer must be computed by @triton.jit kernels that you launch; no
torch operation may compute the gradients on the host.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_lse_kernel(q_ptr, k_ptr, lse_ptr, M, N, d, scale,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < M
    mask_d = offs_d < d
    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    row_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    row_sum = tl.zeros([BLOCK_M], tl.float32)
    for start in range(0, N, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        s = tl.where(mask_n[None, :], s, -float("inf"))
        m_new = tl.maximum(row_max, tl.max(s, axis=1))
        alpha = tl.exp(row_max - m_new)
        p = tl.exp(s - m_new[:, None])
        row_sum = row_sum * alpha + tl.sum(p, axis=1)
        row_max = m_new

    lse = row_max + tl.log(row_sum)
    tl.store(lse_ptr + offs_m, lse, mask=mask_m)


@triton.jit
def _attn_delta_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr,
                       M, N, d, dv, scale,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = offs_m < M
    mask_d = offs_d < d
    mask_dv = offs_dv < dv
    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    do = tl.load(do_ptr + offs_m[:, None].to(tl.int64) * dv + offs_dv[None, :],
                 mask=mask_m[:, None] & mask_dv[None, :], other=0.0)
    lse = tl.load(lse_ptr + offs_m, mask=mask_m, other=0.0)

    delta = tl.zeros([BLOCK_M], tl.float32)
    for start in range(0, N, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        v = tl.load(v_ptr + offs_n[:, None].to(tl.int64) * dv + offs_dv[None, :],
                    mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        s = tl.where(mask_n[None, :], s, -float("inf"))
        p = tl.exp(s - lse[:, None])
        p = tl.where(mask_m[:, None], p, 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        delta += tl.sum(p * dp, axis=1)

    tl.store(delta_ptr + offs_m, delta, mask=mask_m)


@triton.jit
def _attn_dq_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
                    M, N, d, dv, scale,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = offs_m < M
    mask_d = offs_d < d
    mask_dv = offs_dv < dv
    q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_m[:, None] & mask_d[None, :], other=0.0)
    do = tl.load(do_ptr + offs_m[:, None].to(tl.int64) * dv + offs_dv[None, :],
                 mask=mask_m[:, None] & mask_dv[None, :], other=0.0)
    lse = tl.load(lse_ptr + offs_m, mask=mask_m, other=0.0)
    delta = tl.load(delta_ptr + offs_m, mask=mask_m, other=0.0)

    dq = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    for start in range(0, N, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        v = tl.load(v_ptr + offs_n[:, None].to(tl.int64) * dv + offs_dv[None, :],
                    mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        s = tl.where(mask_n[None, :], s, -float("inf"))
        p = tl.exp(s - lse[:, None])
        p = tl.where(mask_m[:, None], p, 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds, k, input_precision="ieee")

    tl.store(dq_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
             dq * scale, mask=mask_m[:, None] & mask_d[None, :])


@triton.jit
def _attn_dkdv_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr,
                      dk_ptr, dv_ptr, M, N, d, dv, scale,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_n = offs_n < N
    mask_d = offs_d < d
    mask_dv = offs_dv < dv
    k = tl.load(k_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :], other=0.0)
    v = tl.load(v_ptr + offs_n[:, None].to(tl.int64) * dv + offs_dv[None, :],
                mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
    kt = tl.trans(k)
    vt = tl.trans(v)

    dk = tl.zeros([BLOCK_N, BLOCK_D], tl.float32)
    dvv = tl.zeros([BLOCK_N, BLOCK_DV], tl.float32)
    for start in range(0, M, BLOCK_M):
        offs_m = start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        q = tl.load(q_ptr + offs_m[:, None].to(tl.int64) * d + offs_d[None, :],
                    mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        do = tl.load(do_ptr + offs_m[:, None].to(tl.int64) * dv + offs_dv[None, :],
                     mask=mask_m[:, None] & mask_dv[None, :], other=0.0)
        lse = tl.load(lse_ptr + offs_m, mask=mask_m, other=0.0)
        delta = tl.load(delta_ptr + offs_m, mask=mask_m, other=0.0)

        s = tl.dot(q, kt, input_precision="ieee") * scale
        s = tl.where(mask_n[None, :], s, -float("inf"))
        p = tl.exp(s - lse[:, None])
        p = tl.where(mask_m[:, None], p, 0.0)
        dp = tl.dot(do, vt, input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dvv += tl.dot(tl.trans(p), do, input_precision="ieee")
        dk += tl.dot(tl.trans(ds), q, input_precision="ieee")

    tl.store(dv_ptr + offs_n[:, None].to(tl.int64) * dv + offs_dv[None, :], dvv,
             mask=mask_n[:, None] & mask_dv[None, :])
    tl.store(dk_ptr + offs_n[:, None].to(tl.int64) * d + offs_d[None, :],
             dk * scale, mask=mask_n[:, None] & mask_d[None, :])


def solve(Q, K, V, dO, dQ, dK, dV, M, N, d, dv):
    BLOCK_M = 64
    KEY_N = 64
    KV_N = 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    BLOCK_DV = max(16, triton.next_power_of_2(dv))
    scale = d ** -0.5
    lse = torch.empty((M,), device=Q.device, dtype=torch.float32)
    delta = torch.empty((M,), device=Q.device, dtype=torch.float32)

    grid_m = (triton.cdiv(M, BLOCK_M),)
    _attn_lse_kernel[grid_m](Q, K, lse, M, N, d, scale,
                             BLOCK_M=BLOCK_M, BLOCK_N=KEY_N, BLOCK_D=BLOCK_D,
                             num_warps=4, num_stages=2)
    _attn_delta_kernel[grid_m](Q, K, V, dO, lse, delta, M, N, d, dv, scale,
                               BLOCK_M=BLOCK_M, BLOCK_N=KEY_N, BLOCK_D=BLOCK_D,
                               BLOCK_DV=BLOCK_DV, num_warps=4, num_stages=1)
    _attn_dq_kernel[grid_m](Q, K, V, dO, lse, delta, dQ, M, N, d, dv, scale,
                            BLOCK_M=BLOCK_M, BLOCK_N=KEY_N, BLOCK_D=BLOCK_D,
                            BLOCK_DV=BLOCK_DV, num_warps=4, num_stages=1)
    _attn_dkdv_kernel[(triton.cdiv(N, KV_N),)](
        Q, K, V, dO, lse, delta, dK, dV, M, N, d, dv, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=KV_N, BLOCK_D=BLOCK_D,
        BLOCK_DV=BLOCK_DV, num_warps=4, num_stages=1)
