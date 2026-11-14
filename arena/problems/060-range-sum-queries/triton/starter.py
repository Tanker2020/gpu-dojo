"""Range-sum queries via one prefix-sum array.

A has N floats, L and R have Q int32 query endpoints; out has Q floats and
starts uninitialized. If l > r the answer is exactly 0, otherwise
sum(A[l..r]). N <= 16,000,000 and Q <= 2,000,000.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def prefix_block_kernel(a_ptr, pref_ptr, totals_ptr, n, BLOCK: tl.constexpr):
    # TODO: block scan of A into pref[1:]; pref[0] is zero.
    pass


def solve(A, L, R, out, N, Q):
    # TODO: build the prefix array, scan block totals, add offsets, answer queries.
    pass
