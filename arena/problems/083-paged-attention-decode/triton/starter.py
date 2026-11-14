"""One decoding step of attention over a paged KV cache.

Q and output are float32 CUDA tensors of shape (B*H, d): query (b, h) is at
(b*H + h)*d. K_cache and V_cache are (num_pages, page_size, H, d) float32:
token t of sequence b lives in logical page t / page_size, whose physical page
is block_table[b*max_pages + t / page_size], at slot t % page_size. seq_lens[b]
is the number of cached tokens (>= 1); the last page is partial and block-table
entries past it are -1. Pages may be shuffled, shared or repeated.

output[b][h] = sum_t softmax_t(q . k_t / sqrt(d)) v_t over the
seq_lens[b] cached tokens. Scores reach hundreds, so use the max trick.
B <= 64, H <= 32, d <= 128, page_size <= 64, max_pages <= 2,048.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import triton
import triton.language as tl


@triton.jit
def paged_attention_kernel(q_ptr, k_ptr, v_ptr, block_table_ptr, seq_lens_ptr, o_ptr,
                           H, d, page_size, max_pages, scale,
                           BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    # TODO: one program per (b, h). Walk the sequence in BLOCK_N-token tiles,
    # map every token through block_table to its physical page and slot, load
    # K and V, and keep a scalar online max/sum plus a BLOCK_D output
    # accumulator. Never touch tokens >= seq_lens[b] or unused table entries.
    pass


def solve(Q, K_cache, V_cache, block_table, seq_lens, output,
          B, H, d, page_size, max_pages, num_pages):
    BLOCK_N = 32
    BLOCK_D = max(16, triton.next_power_of_2(d))
    scale = d ** -0.5
    grid = (B * H,)
    paged_attention_kernel[grid](Q, K_cache, V_cache, block_table, seq_lens, output,
                                 H, d, page_size, max_pages, scale,
                                 BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                                 num_warps=4, num_stages=2)
