# Puzzle T10 - Dot on a tile (reference solution)
#
# One program multiplies a whole small matrix: C (M x N) = A (M x K) @ B (K x N).
# tl.dot multiplies two blocks and adds the products in one operation. With float32
# inputs it uses TF32 by default, which keeps only 10 mantissa bits, so the puzzle
# asks for input_precision="ieee" and full float32 accuracy.
import triton
import triton.language as tl


@triton.jit
def tile_dot_kernel(out_ptr, a_ptr, b_ptr, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + rows[:, None] * K + ks[None, :],
                mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
    b = tl.load(b_ptr + ks[:, None] * N + cols[None, :],
                mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
    acc = tl.dot(a, b, input_precision="ieee")   # full float32, not TF32
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], acc,
             mask=(rows[:, None] < M) & (cols[None, :] < N))


def tile_dot(out, a, b, M, N, K):
    # tl.dot needs M and N at least 1 and K at least 8. Round each side up:
    # tl.arange needs a power-of-two length.
    BLOCK_M = triton.next_power_of_2(M)
    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_K = triton.next_power_of_2(K)
    tile_dot_kernel[(1,)](out, a, b, M, N, K,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
