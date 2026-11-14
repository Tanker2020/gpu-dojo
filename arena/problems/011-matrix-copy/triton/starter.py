"""Copy an M x N matrix.

input and output are float32 CUDA tensors of M*N elements, row-major.
M,N <= 10,000; the largest test is 4096 x 6144. Use 64-bit row offsets.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def copy_kernel(in_ptr, out_ptr, m, n, BM: tl.constexpr, BN: tl.constexpr):
    # TODO: one program owns a BM x BN tile. Mask both axes and copy each
    # element at row * N + col (64-bit offsets).
    pass


def solve(inp, out, M, N):
    BM, BN = 32, 64
    copy_kernel[(triton.cdiv(N, BN), triton.cdiv(M, BM))](inp, out, M, N, BM=BM, BN=BN)
