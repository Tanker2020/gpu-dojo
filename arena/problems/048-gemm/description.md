Write a program that computes the general matrix multiply

`C = alpha · A · B + beta · C`

where `A` is `M × K`, `B` is `K × N` and `C` is `M × N`, all row-major single-precision matrices (element `(i, j)` of `A` is `A[i * K + j]`, and so on). `C` is both an input and the output: it is updated in place.

If `beta == 0`, the old contents of `C` are **not read**: they are ignored even if they contain NaN or infinity, and the result is exactly `alpha · A · B`. (This is the BLAS rule. A kernel that computes `alpha * acc + 0 * C` returns NaN when `C` held NaN.)

GEMM is the workhorse of deep learning and scientific computing, and the problem every GPU programmer is measured on: the gap between a one-line-per-element kernel and a well-tiled, register-blocked one is more than an order of magnitude. Use ordinary FP32 arithmetic (no tensor cores, no TF32). Results are compared with a double-precision reference with an absolute tolerance of `1e-3` plus a relative tolerance of `1e-4`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `C` is an in/out device pointer. `A` and `B` must not be modified. The benchmark restores `C` between timed calls, so it does not drift.
- M, N, K can be any positive integers (not necessarily multiples of your tile sizes); element `(i, j)` of `C` is `C[i * N + j]`.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned (but rows are only aligned if the width is a multiple of 4).
## Constraints
- 1 ≤ M, N, K ≤ 8,192 (M · N ≤ 40,000,000)
- -1.0 ≤ A[i][k], B[k][j], C[i][j] ≤ 1.0 in the tests; alpha and beta are small floats (|·| ≤ 4)
- Performance is measured with M = N = K = 2048 and with M = 4000, N = 1500, K = 2500
