"""All-pairs gravitational acceleration with softening.

pos is float32 (N, 4) AoS: x, y, z, mass per body; acc is (N, 3) and starts
uninitialized. For body i: sum over j != i of m_j * (p_j-p_i) /
(|p_j-p_i|^2 + eps^2)^(3/2). N <= 200,000; eps is a Python float.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def nbody_kernel(pos_ptr, acc_ptr, n, eps2, BI: tl.constexpr, BJ: tl.constexpr):
    # TODO: tile bodies i and j; broadcast the coordinates, form the softened
    # force, and sum over j for each i.
    pass


def solve(pos, acc, N, eps):
    BI, BJ = 32, 64
    nbody_kernel[(triton.cdiv(N, BI),)](pos, acc, N, eps * eps, BI=BI, BJ=BJ)
