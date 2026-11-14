"""Backward pass of non-causal single-head scaled dot-product attention.

Q (M, d), K (N, d), V (N, dv) and dO (M, dv) are float32 CUDA tensors, all
row-major (element (i, c) of a matrix is at i * d + c, rows dense).  dQ (M, d),
dK (N, d) and dV (N, dv) start uninitialized; every element of all three must
be written.  M, N, d and dv are Python ints with 1 <= M, N <= 8,192 and
1 <= d, dv <= 64.  They differ from each other in most tests, so a swapped
index or operand shows up immediately.  scale = d ** -0.5.

For every query row i, with S_ij = scale * q_i . k_j and P the row softmax,
dP_ij = dO_i . V_j, delta_i = sum_j P_ij dP_ij, dS_ij = P_ij (dP_ij - delta_i):
    dV = P^T dO,   dQ = scale * dS K,   dK = scale * dS^T Q.
The scores can reach a few hundred, so the softmax must subtract the row
maximum; exp of a padded key must contribute exactly 0 to every sum.

The M x N matrices must not be materialized.  Save lse[i] = m + log(l) once
(natural log, stable online max/sum), then rebuild P and dS tile by tile and
accumulate the three outputs.  Each output row is owned by exactly one
program, so no atomics are needed: four kernels (lse, delta, dQ, dK/dV).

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
    # TODO: one program owns BLOCK_M query rows.  Load the Q tile, then walk the
    # keys in BLOCK_N tiles: load the K tile, s = tl.dot(q, tl.trans(k)) * scale,
    # set the keys >= N to -inf, update the online maximum and the rescaled
    # sum, and finally store lse = m + tl.log(l) for the query rows < M.
    pass


@triton.jit
def _attn_delta_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr,
                       M, N, d, dv, scale,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr):
    # TODO: one program owns BLOCK_M query rows.  Load Q, dO and lse, then walk
    # the key tiles: rebuild s = tl.dot(q, tl.trans(k)) * scale with -inf past
    # N, p = exp(s - lse) (0 for padded keys and padded query rows),
    # dp = tl.dot(dO, tl.trans(V)), and add sum_j p * dp to this row's delta;
    # store delta[i] for i < M.
    pass


@triton.jit
def _attn_dq_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
                    M, N, d, dv, scale,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr):
    # TODO: same P and dP recomputation as the delta kernel, then
    # dS = P * (dP - delta), dQ += tl.dot(dS, K_tile), and store dQ * scale
    # with the query-row and feature masks.
    pass


@triton.jit
def _attn_dkdv_kernel(q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr,
                      dk_ptr, dv_ptr, M, N, d, dv, scale,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr):
    # TODO: one program owns BLOCK_N key rows; load their K and V once.  Walk
    # the query tiles: rebuild P from lse, dp = tl.dot(dO, tl.trans(V)),
    # dS = P * (dP - delta), accumulate dV += tl.dot(tl.trans(P), dO) and
    # dK += tl.dot(tl.trans(dS), Q), then store dV and dK * scale under the
    # key and feature masks.
    pass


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
