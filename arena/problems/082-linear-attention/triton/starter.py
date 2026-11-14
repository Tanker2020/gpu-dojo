"""Causal linear attention with the feature map phi(x) = x + 1 if x > 0 else exp(x).

Q, K, V and output are float32 CUDA tensors of shape (H*S, d): element (h, i, c)
is at (h*S + i)*d + c. For every head and position i,
num_i = sum_{j<=i} (phi(q_i) . phi(k_j)) v_j and
den_i = sum_{j<=i} phi(q_i) . phi(k_j) + 1e-6, and output_i = num_i / den_i.
phi applies to Q and K only, never to V. 1 <= H <= 64, 1 <= S <= 65,536,
1 <= d <= 64, H*S*d <= 134,217,728; S = 32,768 rules out an S x S matrix.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute attention on the host.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def chunk_state_kernel(k_ptr, v_ptr, state_ptr, S, d, nch,
                       C: tl.constexpr, BD: tl.constexpr):
    # TODO: for one (chunk, head), load phi(K) and V tiles of C tokens, compute
    # the chunk contribution dS = phi(K)^T V (BD x BD) and dz = sum phi(K), and
    # store them in the per-chunk state slot.
    pass


@triton.jit
def chunk_prefix_kernel(state_ptr, nch, E, nbe, BE: tl.constexpr):
    # TODO: each program owns BE elements of one head's state; walk its chunks
    # in order, store the running sum BEFORE each chunk (exclusive scan), then
    # add the chunk's own dS/dz. This turns per-chunk states into prefix states.
    pass


@triton.jit
def chunk_out_kernel(q_ptr, k_ptr, v_ptr, state_ptr, o_ptr, S, d, nch,
                     C: tl.constexpr, BD: tl.constexpr):
    # TODO: for one (chunk, head), load phi(Q), phi(K), V and the prefix state.
    # output = (phi(Q) S_before + A V) / (phi(Q) z_before + sum(A) + 1e-6),
    # where A = phi(Q) phi(K)^T is masked to j <= i inside the chunk.
    pass


def solve(Q, K, V, output, H, S, d):
    C = 64
    BE = 256
    BD = max(16, triton.next_power_of_2(d))
    nch = (S + C - 1) // C
    E = d * d + d
    nbe = (E + BE - 1) // BE
    state = torch.empty((H * nch * E,), device=Q.device, dtype=torch.float32)
    chunk_state_kernel[(nch, H)](K, V, state, S, d, nch, C=C, BD=BD,
                                 num_warps=4, num_stages=2)
    chunk_prefix_kernel[(H * nbe,)](state, nch, E, nbe, BE=BE)
    chunk_out_kernel[(nch, H)](Q, K, V, state, output, S, d, nch, C=C, BD=BD,
                               num_warps=4, num_stages=2)
