"""2D max pooling with padding and stride.

input is float32 (N*C, H, W); out is (N*C, OH, OW) with
OH=(H+2P-K)//S+1 and OW=(W+2P-K)//S+1. Padding is -infinity.
K,S,P <= 15; N*C*H*W <= 70,000,000. Every output written; exact check.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def maxpool_kernel(input_ptr, out_ptr, h, w, k, s, p, oh, ow, BLOCK: tl.constexpr):
    # TODO: one lane owns one output pixel. Max over the K x K window, using
    # -inf for out-of-bounds positions, and store it.
    pass


def solve(inp, out, N, C, H, W, K, S, P):
    OH = (H + 2 * P - K) // S + 1
    OW = (W + 2 * P - K) // S + 1
    BLOCK = 1024
    total = N * C * OH * OW
    maxpool_kernel[(triton.cdiv(total, BLOCK),)](inp, out, H, W, K, S, P, OH, OW, BLOCK=BLOCK)
