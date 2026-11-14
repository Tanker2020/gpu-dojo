"""Top-k largest values.

input is float32 (N,), values is float32 (k,) and indices is int32 (k,); both
outputs start uninitialized. N and k are Python ints, 1 <= k <= 64 <= N.
values must be the k largest values in descending order. indices[i] must be a
valid, distinct index with input[indices[i]] == values[i]; with ties any
consistent set of indices is accepted (the smallest indices are the reference
choice). A test has only a few distinct values, so ties matter.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.topk/sort may compute the answer on the host.
"""
import triton
import triton.language as tl


@triton.jit
def topk_kernel(input_ptr, values_ptr, indices_ptr, N, k, BLOCK: tl.constexpr):
    # TODO: k is at most 64. tl.topk needs a power-of-two k, so select 64
    # candidates per block and merge; pack value and index into one int64 so a
    # sort orders by value and breaks ties by the smaller index.
    offs = tl.arange(0, BLOCK)
    tl.store(values_ptr + offs, 0.0, mask=offs < k)
    tl.store(indices_ptr + offs, 0, mask=offs < k)


def solve(input, values, indices, N, k):
    BLOCK = 1024
    topk_kernel[(triton.cdiv(N, BLOCK),)](input, values, indices, N, k, BLOCK=BLOCK)
