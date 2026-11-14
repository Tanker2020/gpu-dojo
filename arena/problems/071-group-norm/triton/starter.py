"""Group normalization over contiguous (channel, spatial) groups.

x and y are float32 (N, C, S); gamma and beta have C entries; G divides C.
Each (sample, group) owns C/G channels, i.e. a contiguous run of (C/G)*S
values. Use the biased variance and a two-pass mean/centred-square reduction.
N*C*S <= 100,000,000; atol 2e-4 / rtol 2e-4.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def group_norm_kernel(x_ptr, gamma_ptr, beta_ptr, y_ptr, c, s, g, eps, BLOCK: tl.constexpr):
    # TODO: one program per (sample, group): mean, centred variance, then
    # normalize with the channel's gamma/beta.
    pass


def solve(x, gamma, beta, y, N, C, S, G, eps):
    BLOCK = 1024
    group_norm_kernel[(N * G,)](x, gamma, beta, y, C, S, G, eps, BLOCK=BLOCK)
