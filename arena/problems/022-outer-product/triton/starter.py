"""Outer product: out[i*N+j] = u[i] * v[j].

u has M floats, v has N floats, out has M*N float32 values row-major.
M*N <= 100,000,000; the benchmark is M=N=8192. Every element of out must
be written; u and v must not change. Exact check.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def outer_kernel(u_ptr, v_ptr, out_ptr, m, n, BM: tl.constexpr, BN: tl.constexpr):
    # TODO: load BM values of u and BN values of v once, then store their outer
    # product in a BM x BN tile (64-bit row offsets, masks on both axes).
    pass


def solve(u, v, out, M, N):
    BM, BN = 32, 64
    outer_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](u, v, out, M, N, BM=BM, BN=BN)
