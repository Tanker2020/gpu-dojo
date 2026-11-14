"""Sum of an array.

input is a float32 CUDA tensor of shape (N,); output is a float32 CUDA tensor
of shape (1,). N is a Python int and can be 1 or 50,000,000.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.sum may compute the answer on the host.
"""
# This naive version is slower because it uses 64-element blocks: a 40M-element
# array needs 625,000 programs and one global atomic per program, so the atomic
# unit is fed 1/16 as much work as the solution's 1024-element blocks.
import triton
import triton.language as tl


@triton.jit
def zero_kernel(out_ptr):
    tl.store(out_ptr, 0.0)


@triton.jit
def sum_atomic_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(out_ptr, tl.sum(v, axis=0))


def solve(input, output, N):
    BLOCK = 64
    zero_kernel[(1,)](output)
    sum_atomic_kernel[(triton.cdiv(N, BLOCK),)](input, output, N, BLOCK=BLOCK)
