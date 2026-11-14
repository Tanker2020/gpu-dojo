"""Single-head scaled dot-product attention: output = softmax(Q K^T / sqrt(d)) V.

Q, K and V are float32 CUDA tensors of shape (M, d), (N, d), (N, d) and output
is (M, d); all are row-major with row stride d. M, N <= 16,384 and 1 <= d <= 128.
Scores can reach magnitude ~100, so subtract the row maximum. Never build the
M x N score matrix: keep a running maximum, sum and output accumulator per
query row while streaming K and V tiles.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import triton
import triton.language as tl


@triton.jit
def attention_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, N, d, scale,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # TODO: one program owns BLOCK_M query rows. Load that Q tile, then walk the
    # keys in BLOCK_N tiles: load K transposed, qk = tl.dot(q, k) * scale, mask
    # keys >= N, update the online maximum/sum and rescale acc, load V and add
    # tl.dot(p, v). Finally store acc / l with query and d masks.
    pass


def solve(Q, K, V, output, M, N, d):
    BLOCK_M, BLOCK_N = 32, 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    stages = 2 if d <= 64 else 1
    grid = (triton.cdiv(M, BLOCK_M),)
    attention_kernel[grid](Q, K, V, output, M, N, d, scale,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                           num_warps=4, num_stages=stages)
