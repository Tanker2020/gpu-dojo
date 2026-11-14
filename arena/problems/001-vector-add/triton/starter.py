"""Element-wise vector addition: C = A + B.

A, B and C are float32 CUDA tensors of shape (N,); N is a Python int and can
be 1 or 25,000,000. The last block of threads is usually a partial one, so the
tail needs a mask.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may add the vectors on the host.
"""
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    # TODO: compute this program's element offsets, load A and B with a mask,
    # add them and store the result into C.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(c_ptr + offs, 0.0, mask=mask)


def solve(A, B, C, N):
    BLOCK = 1024
    grid = (triton.cdiv(N, BLOCK),)
    vector_add_kernel[grid](A, B, C, N, BLOCK=BLOCK)
