"""Per-row symmetric int8 quantization.

X is float32 (M, N), Q is int8 (M, N) and scale is float32 (M,). M and N are
Python ints. For each row: scale[r] = max(abs(X[r])) / 127 and
Q[r][j] = clamp(round_half_to_even(X[r][j] / scale[r]), -127, 127). A row of
zeros has scale 0 and Q = 0. N can be 1 or odd, so rows need a tail mask.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may quantize on the host. Round half to even, not away
from zero: rint is the operation you want.
"""
import triton
import triton.language as tl


@triton.jit
def quantize_kernel(x_ptr, q_ptr, scale_ptr, N, BLOCK: tl.constexpr):
    # TODO: one program owns one row. First find the row's absmax and write
    # scale[r]; then re-read the row and write Q. Use a safe divisor when the
    # scale is 0.
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(q_ptr + r.to(tl.int64) * N + offs, 0, mask=mask)
    tl.store(scale_ptr + r, 0.0)


def solve(X, Q, scale, M, N):
    BLOCK = 1024
    quantize_kernel[(M,)](X, Q, scale, N, BLOCK=BLOCK)
