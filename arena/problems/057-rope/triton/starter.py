"""Rotary position embedding (rotate-half layout).

x and out are float32 CUDA tensors of shape (S*NH, D); pos has S int32
positions; D is even and <= 256. Pair i with i+D/2 and rotate by
pos[s] * base^(-2i/D). S*NH*D <= 70,000,000; base <= 1e6.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def rope_kernel(x_ptr, pos_ptr, out_ptr, nh, d, half, log2base, BLOCK: tl.constexpr):
    # TODO: one program owns one token. Compute the D/2 cos/sin table once,
    # then rotate the pair (i, i+D/2) for every head.
    pass


def solve(x, pos, out, S, NH, D, base):
    import math
    half = D // 2
    BLOCK = triton.next_power_of_2(half)
    rope_kernel[(S,)](x, pos, out, NH, D, half, math.log2(base), BLOCK=BLOCK)
