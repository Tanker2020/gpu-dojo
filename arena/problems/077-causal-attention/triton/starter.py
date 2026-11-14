"""Causal (decoder-style) single-head attention: output = softmax(masked Q K^T / sqrt(d)) V.

Q, K and V are float32 CUDA tensors of shape (S, d) and output is (S, d);
all are row-major with row stride d. S <= 16,384 and 1 <= d <= 128. Query i may
attend only to keys j <= i (its own key included), so row 0 is exactly V[0].
Scores can reach magnitude ~100, and future keys can be larger than visible
ones: take the maximum over visible keys only and never build the S x S matrix.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import triton
import triton.language as tl


@triton.jit
def causal_attention_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S, d, scale,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # TODO: one program owns BLOCK_M consecutive query rows and stops its key
    # loop at min(S, q0 + BLOCK_M). Load K transposed, qk = tl.dot(q, k) * scale,
    # mask j <= i and j < S to -inf, update the online max/sum and acc, load V
    # and add tl.dot(p, v). Store acc / l with row and d masks.
    pass


def solve(Q, K, V, output, S, d):
    BLOCK_M, BLOCK_N = 32, 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    stages = 2 if d <= 64 else 1
    grid = (triton.cdiv(S, BLOCK_M),)
    causal_attention_kernel[grid](Q, K, V, output, S, d, scale,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                                  num_warps=4, num_stages=stages)
