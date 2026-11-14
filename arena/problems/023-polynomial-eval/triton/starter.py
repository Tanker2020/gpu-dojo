"""Evaluate a polynomial with Horner's rule.

coeffs has D floats in ascending order; x has N floats; out has N floats.
D <= 32, N <= 25,000,000 in tests; coefficients must not change.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def poly_kernel(coeff_ptr, x_ptr, out_ptr, d, n, BLOCK: tl.constexpr):
    # TODO: start with coeff[d-1] and fold in coeff[d-2] ... coeff[0] with
    # Horner's rule: r = r * x + coeff[k].
    pass


def solve(coeffs, x, out, D, N):
    BLOCK = 1024
    poly_kernel[(triton.cdiv(N, BLOCK),)](coeffs, x, out, D, N, BLOCK=BLOCK)
