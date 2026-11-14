# Puzzle T11 - Tiled matmul
#
# C = A @ B for any M, N and K. One program owns a BLOCK_M x BLOCK_N tile of C and
# loops along K in steps of BLOCK_K, adding tl.dot(a, b) into an accumulator.
# The edges need masks with other=0.0, and the strides come in as arguments.
import triton
import triton.language as tl


@triton.jit
def matmul_tiled_kernel(c_ptr, a_ptr, b_ptr, M, N, K,
                        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # FILL ME IN (roughly 16 lines): the two program ids, the row and column
    # vectors, the K vector, the loop over tl.cdiv(K, BLOCK_K), two masked loads
    # with other=0.0, acc += tl.dot(..., input_precision="ieee"), and a masked store
    pass


def matmul_tiled(out, a, b, M, N, K):
    # FILL ME IN (roughly 7 lines): three block sizes, the 2D grid rounded up in
    # both directions, the six strides, and the launch
    pass
