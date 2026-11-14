"""Causal sliding-window attention over H independent heads.

Q, K, V and output are float32 CUDA tensors of shape (H*S, d): element (h, i, c)
is at (h*S + i)*d + c. Query i sees only the W most recent keys,
max(0, i - W + 1) <= j <= i (itself included); W may be larger than S, and W = 1
means output = V. Scores reach magnitude ~100. 1 <= H <= 64, 1 <= S <= 16,384,
1 <= d <= 128, 1 <= W <= 1,000,000.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import triton
import triton.language as tl


@triton.jit
def window_attention_kernel(q_ptr, k_ptr, v_ptr, o_ptr, S, d, W, scale,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # TODO: one program owns BLOCK_M query rows of one head (program_id(1)).
    # Visit only the key tiles that overlap the union of the rows' windows, and
    # mask each row with j <= i and j >= i - W + 1. Keep the online max/sum/acc;
    # a row can have seen no visible key yet, so avoid exp(-inf - (-inf)) = NaN.
    # Store acc / l with row and d masks.
    pass


def solve(Q, K, V, output, H, S, d, W):
    BLOCK_M, BLOCK_N = 32, 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    stages = 2 if d <= 64 else 1
    grid = (triton.cdiv(S, BLOCK_M), H)
    window_attention_kernel[grid](Q, K, V, output, S, d, W, scale,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                                  num_warps=4, num_stages=stages)
