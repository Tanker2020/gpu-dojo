"""FlashAttention forward for one attention head with head dimension fixed at 64.

Q, K and V are float32 CUDA tensors of shape (S, 64); output is (S, 64) and lse
is (S,). Scores are Q K^T / 8 (8 = sqrt(64)); lse[i] is the natural log of the
row's exp-sum, lse = m + ln(sum(exp(s - m))). With causal = 1 query i sees only
keys j <= i; with causal = 0 it sees all S keys. S can be 65,536, so the S x S
score matrix must never be stored: stream key tiles and keep an online max, sum
and output accumulator.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import triton
import triton.language as tl


@triton.jit
def flash_kernel(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, S, causal, scale,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    # TODO: one program owns BLOCK_M query rows. For causal = 1 stop the key loop
    # at min(S, q0 + BLOCK_M); otherwise walk all S keys. Per tile: qk = tl.dot(q, k)
    # * scale, mask j < S and (causal) j <= i to -inf, update m/l/acc with online
    # rescaling, then add tl.dot(p, v). Store output = acc / l and
    # lse = m + ln(l) with a row mask.
    pass


def solve(Q, K, V, output, lse, S, causal):
    BLOCK_M, BLOCK_N, D = 64, 32, 64
    scale = D ** -0.5
    grid = (triton.cdiv(S, BLOCK_M),)
    flash_kernel[grid](Q, K, V, output, lse, S, causal, scale,
                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=D,
                       num_warps=4, num_stages=2)
