"""Dequantize packed int4 values: out[i] = (nibble(i) - 8) * scale[i//G].

packed is uint8 with two nibbles per byte (low nibble first); scales is float32
with ceil(N/G) entries; out is float32 with N values. G is arbitrary, N may be
odd, N <= 100,000,000. Every output element must be written.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def dequant_kernel(packed_ptr, scales_ptr, out_ptr, n, g, BLOCK: tl.constexpr):
    # TODO: one program owns BLOCK 8-element words. Load the packed bytes,
    # extract the eight nibbles, subtract 8, multiply by scale[i//G], and store.
    pass


def solve(packed, scales, out, N, G):
    BLOCK = 1024
    dequant_kernel[(triton.cdiv((N + 7) // 8, BLOCK),)](packed, scales, out, N, G, BLOCK=BLOCK)
