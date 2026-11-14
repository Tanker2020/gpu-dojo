"""Grouped-query attention: query head h reads key/value head h / (Hq / Hkv).

Q and output are float32 CUDA tensors of shape (B*Hq*Sq, d); K and V are
(B*Hkv*Skv, d). Element (b, h, i, c) is at ((b*Hq + h)*Sq + i)*d + c and
element (b, k, j, c) of K/V is at ((b*Hkv + k)*Skv + j)*d + c. Query i sits at
absolute position Skv - Sq + i and sees the keys 0 .. Skv - Sq + i (itself
included); with Sq = 1 it sees the whole cache. Scores reach magnitude ~100.
1 <= Hkv <= Hq <= 64, 1 <= Sq <= Skv <= 8,192, d <= 128.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import triton
import triton.language as tl


@triton.jit
def gqa_kernel(q_ptr, k_ptr, v_ptr, o_ptr, Hq, Hkv, Sq, Skv, d, scale,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # TODO: program (query block, b*Hq+h) picks kv head h / (Hq/Hkv). Load the
    # Q tile, stop the key loop at the last key its latest query can see, and
    # mask each row with j <= Skv - Sq + i. Keep the online max/sum/acc while
    # streaming K and V tiles; store every query row with row and d masks.
    pass


def solve(Q, K, V, output, B, Hq, Hkv, Sq, Skv, d):
    BLOCK_M, BLOCK_N = 32, 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    stages = 2 if d <= 64 else 1
    grid = (triton.cdiv(Sq, BLOCK_M), B * Hq)
    gqa_kernel[grid](Q, K, V, output, Hq, Hkv, Sq, Skv, d, scale,
                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                     num_warps=4, num_stages=stages)
