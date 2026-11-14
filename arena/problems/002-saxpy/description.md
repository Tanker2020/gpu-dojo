Write a program that computes the classic BLAS level-1 operation SAXPY ("single-precision a times x plus y"). Given a scalar `a` and two arrays `x` and `y` of `N` floats, compute `out[i] = a * x[i] + y[i]` for every `0 ≤ i < N`.

`x`, `y` and `out` live in GPU memory; `solve` receives device pointers. The scalar `a` is an ordinary argument passed by value from the host, so you can hand it straight to your kernel.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` and `y` is an input and must not be modified. Every element of `out` must be written.
- The results are compared with a tolerance (absolute 1e-3 plus relative 1e-5), so fused multiply-add is fine.

## Constraints
- 1 ≤ N ≤ 100,000,000
- -100.0 ≤ x[i], y[i] ≤ 100.0
- -10.0 ≤ a ≤ 10.0
- Performance is measured with N = 25,000,000
