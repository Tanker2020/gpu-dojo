# Puzzle T16 - Attention
#
# O = softmax(Q K^T / sqrt(d)) V for one head. Q, K and V are n x d float32 matrices;
# O is n x d. One program owns a block of BLOCK_M query rows and walks over K and V
# in blocks of BLOCK_N.
#
# Instead of storing the n x n score matrix, keep three running values per query row:
#   m_i: the largest score seen so far
#   l_i: the sum of exp(score - m_i) over the keys seen so far
#   acc: the sum of exp(score - m_i) * V over the keys seen so far
# When a block raises the maximum, rescale the old l_i and acc before adding the block.
import math

import triton
import triton.language as tl


@triton.jit
def attention_kernel(out_ptr, q_ptr, k_ptr, v_ptr, n, d, scale,
                     stride_qm, stride_qd, stride_km, stride_kd,
                     stride_vm, stride_vd, stride_om, stride_od,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # FILL ME IN (roughly 24 lines):
    #   1. this program's query rows, load Q with a mask and other=0.0
    #   2. m_i = -inf, l_i = 0, acc = 0
    #   3. for each block of keys: transposed K load, tl.dot(q, k) * scale,
    #      mask the empty keys to -inf, m_new, alpha = exp(m_i - m_new),
    #      p = exp(qk - m_new), l_i = l_i * alpha + sum(p), acc *= alpha
    #   4. load V, acc += tl.dot(p, v) with input_precision="ieee"
    #   5. store acc / l_i with the query mask
    pass


def attention(out, q, k, v, seq_len, head_dim):
    # FILL ME IN (roughly 8 lines): block sizes, the scale, the grid, the strides,
    # and the launch
    pass
