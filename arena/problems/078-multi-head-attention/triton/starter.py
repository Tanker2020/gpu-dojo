"""Multi-head attention over a batch of padded sequences.

Q, K, V and output are float32 CUDA tensors of shape (B*H*S, d): element
(b, h, i, c) is at ((b*H + h)*S + i)*d + c. lens is an int32 CUDA tensor of B
valid key counts, 1 <= lens[b] <= S. Every query row 0..S-1 is computed, but
only the keys j < lens[b] participate; the K/V rows from lens[b] to S-1 are
padding and must be ignored. 1 <= B, H <= 64, S <= 4096, d <= 128.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import triton
import triton.language as tl


@triton.jit
def multi_head_attention_kernel(q_ptr, k_ptr, v_ptr, lens_ptr, o_ptr, H, S, d, scale,
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # TODO: program (query block, b*H+h) selects one (batch, head) slab of S*d
    # floats; its key count is lens[b]. Load the Q tile, stream only the
    # BLOCK_N key tiles below that count, keep the online max/sum/acc, and store
    # every query row (padding rows included) with row and d masks.
    pass


def solve(Q, K, V, lens, output, B, H, S, d):
    BLOCK_M, BLOCK_N = 32, 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    stages = 2 if d <= 64 else 1
    grid = (triton.cdiv(S, BLOCK_M), B * H)
    multi_head_attention_kernel[grid](Q, K, V, lens, output, H, S, d, scale,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                                      num_warps=4, num_stages=stages)
