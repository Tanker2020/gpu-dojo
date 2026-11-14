Write a program that evaluates a polynomial of degree `D - 1` at `N` points. The coefficients are `coeffs[0..D)` in **ascending** order, so

`out[i] = coeffs[0] + coeffs[1]·x + coeffs[2]·x² + ... + coeffs[D-1]·x^(D-1)`  with `x = x[i]`.

The natural method is **Horner's rule**, `((c[D-1]·x + c[D-2])·x + ...)·x + c[0]`, which needs only `D` fused multiply-adds. The result is compared with a tolerance (absolute 1e-3 plus relative 1e-4), so any sensible evaluation order is accepted.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `coeffs` and `x` must not be modified. Every element of `out` must be written.
## Constraints
- 1 ≤ D ≤ 32
- 1 ≤ N ≤ 100,000,000
- -1.0 ≤ coeffs[k] ≤ 1.0, -1.0 ≤ x[i] ≤ 1.0 (so no intermediate value can overflow)
- Performance is measured with D = 32 and N = 25,000,000
