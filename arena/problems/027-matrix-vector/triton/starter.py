"""Matrix-vector product: y[i] = sum_j A[i, j] * x[j].

A is a float32 CUDA tensor of shape (M, N), row-major; x has N floats; y has
M floats and starts uninitialized. M*N <= 100,000,000; the benchmark is
16384 x 4096. Use 64-bit row offsets and mask the tail.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def gemv_kernel(a_ptr, x_ptr, y_ptr, m, n, BLOCK: tl.constexpr):
    # TODO: one program owns one row. Accumulate the masked dot product over
    # chunks of the row and store it in y[row].
    pass


def solve(A, x, y, M, N):
    BLOCK = 1024
    gemv_kernel[(M,)](A, x, y, M, N, BLOCK=BLOCK)
