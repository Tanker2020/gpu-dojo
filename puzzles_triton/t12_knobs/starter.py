# Puzzle T12 - Compiler knobs
#
# The same tiled matmul as T11, but this time Triton chooses BLOCK_M, BLOCK_N,
# BLOCK_K, num_warps and num_stages. Put a @triton.autotune list of triton.Config
# entries on the kernel, with key=["M", "N", "K"], and the grid becomes a function
# of the chosen block sizes (META).
import triton
import triton.language as tl


# FILL ME IN (roughly 8 lines): a list of at least four triton.Config entries,
# from a 32 x 32 tile to a 128 x 128 one, with 4 or 8 warps and 3 or 4 stages
#
# FILL ME IN: the @triton.autotune decorator, above @triton.jit
@triton.jit
def matmul_tuned_kernel(c_ptr, a_ptr, b_ptr, M, N, K,
                        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # FILL ME IN (roughly 16 lines): the same body as T11's matmul_tiled_kernel
    pass


def matmul_tuned(out, a, b, M, N, K):
    # FILL ME IN (roughly 6 lines): a grid function of META, then the launch with the
    # six strides and no block sizes (autotune supplies them)
    pass
