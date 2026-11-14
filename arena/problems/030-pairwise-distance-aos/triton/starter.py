"""Pairwise distance for an array of 3D points (AoS).

p and q are float32 CUDA tensors of 3*N interleaved coordinates: point i is
(p[3i], p[3i+1], p[3i+2]). out has N floats; N <= 16,000,000 in tests.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def distance_kernel(p_ptr, q_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # TODO: load the three coordinates of each point with offsets 3i, 3i+1 and
    # 3i+2, take the squared differences, sqrt, and store one distance per point.
    pass


def solve(p, q, out, N):
    BLOCK = 1024
    distance_kernel[(triton.cdiv(N, BLOCK),)](p, q, out, N, BLOCK=BLOCK)
