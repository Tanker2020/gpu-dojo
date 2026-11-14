"""Scatter-add: out[idx[i]] += val[i].

idx is int32 (N,), val is float32 (N,), out is float32 (M,) and is also an
input (in/out): the updates add to the values already in out. N and M are
Python ints. Every idx[i] is in [0, M). Many updates can hit the same bin, so
the additions must not lose updates.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may do the accumulation on the host. Triton has no
shared-memory private copy of out; use atomics or group the updates.
"""
import triton
import triton.language as tl


@triton.jit
def scatter_kernel(idx_ptr, val_ptr, out_ptr, N, M, BLOCK: tl.constexpr, NPROG: tl.constexpr):
    # TODO: add val[i] into out[idx[i]] for every i. Several updates can hit
    # the same bin, so a plain store loses all but one of them.
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, N, NPROG * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        i = tl.load(idx_ptr + offs, mask=mask, other=0)
        tl.store(out_ptr + i, 0.0, mask=mask)


def solve(idx, val, out, N, M):
    BLOCK = 1024
    nprog = min(1024, max(1, triton.cdiv(N, BLOCK)))
    scatter_kernel[(nprog,)](idx, val, out, N, M, BLOCK=BLOCK, NPROG=nprog)
