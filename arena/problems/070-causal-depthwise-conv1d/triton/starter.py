"""Causal depthwise 1D convolution.

x is float32 (batch, C, L); w is (C, K); bias is (C); y has the same shape as
x. y[b,c,t] = bias[c] + sum_j w[c,j] * x[b,c,t-(K-1)+j], with zeros before
the start. Channels never mix. K <= 16; batch*C*L <= 100,000,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def causal_conv_kernel(x_ptr, w_ptr, bias_ptr, y_ptr, c, l, k,
                       BL: tl.constexpr, BK: tl.constexpr):
    # TODO: one program owns BL outputs of one (batch, channel) row. Build the
    # (BL, K) masked tile with zero padding on the left and tl.sum over taps.
    pass


def solve(x, w, bias, y, batch, C, L, K):
    BL, BK = 128, 16
    causal_conv_kernel[(triton.cdiv(L, BL), C, batch)](
        x, w, bias, y, C, L, K, BL=BL, BK=BK)
