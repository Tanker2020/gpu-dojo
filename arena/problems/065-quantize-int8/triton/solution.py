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
    r = tl.program_id(0)
    base = r.to(tl.int64) * N
    amax = 0.0
    for j in range(0, N, BLOCK):
        offs = j + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    s = amax / 127.0
    tl.store(scale_ptr + r, s)

    safe = tl.where(s == 0.0, 1.0, s)
    for j in range(0, N, BLOCK):
        offs = j + tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
        q = tl.extra.cuda.libdevice.rint(v / safe)
        q = tl.maximum(-127.0, tl.minimum(127.0, q))
        q = tl.where(s == 0.0, 0.0, q)
        tl.store(q_ptr + base + offs, q.to(tl.int8), mask=mask)


def solve(X, Q, scale, M, N):
    BLOCK = 1024
    quantize_kernel[(M,)](X, Q, scale, N, BLOCK=BLOCK)
