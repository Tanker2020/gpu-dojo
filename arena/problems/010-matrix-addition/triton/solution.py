"""Matrix addition: C = A + B.

A, B and C are float32 CUDA tensors of shape (M, N), row-major and contiguous.
M and N are Python ints. Some tests have M or N equal to 1 and neither is
always a multiple of a block size, so both axes need a mask.

Rules: the answer must be computed by a @triton.jit kernel that you launch.
No torch operation may do the arithmetic on the host.
"""
import triton
import triton.language as tl


@triton.jit
def matrix_add_kernel(a_ptr, b_ptr, c_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # A 2D tile keeps consecutive lanes on consecutive columns, so both loads
    # and the store are coalesced. Rows are 64-bit: row * N can exceed 2^31.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    offs = rows[:, None].to(tl.int64) * N + cols[None, :]
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(c_ptr + offs, a + b, mask=mask)


def solve(A, B, C, M, N):
    BLOCK_M, BLOCK_N = 32, 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matrix_add_kernel[grid](A, B, C, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
