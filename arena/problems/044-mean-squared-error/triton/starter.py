"""Mean squared error: out[0] = mean((pred[i] - target[i])^2).

pred and target are float32 CUDA tensors of N elements; out is one float and
starts uninitialized. N <= 40,000,000 in tests. Compute the squared difference
directly (do not expand it into p^2 - 2pt + t^2).
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def mse_partial_kernel(pred_ptr, target_ptr, part_ptr, n, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    # TODO: each program sums (pred-target)^2 over one chunk and stores the partial.
    pass


def solve(pred, target, out, N):
    # TODO: allocate the partials, launch mse_partial_kernel, then reduce them
    # and divide by N.
    pass
