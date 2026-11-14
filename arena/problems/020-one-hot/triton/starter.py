"""One-hot encode N labels into an N x C float matrix.

labels is int32 of N values in [0,C); out has N*C float32 values, row-major.
N*C <= 200,000,000; the benchmark is N=500,000, C=128. Every element of out
(including zeros) must be written; labels must not change.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def onehot_kernel(labels_ptr, out_ptr, n, c, BM: tl.constexpr, BN: tl.constexpr):
    # TODO: load BM labels once, compare them with BN column indices, and store
    # 1.0/0.0 at row*C + col (64-bit offsets).
    pass


def solve(labels, out, N, C):
    BM, BN = 16, 128
    onehot_kernel[(triton.cdiv(C, BN), triton.cdiv(N, BM))](labels, out, N, C, BM=BM, BN=BN)
