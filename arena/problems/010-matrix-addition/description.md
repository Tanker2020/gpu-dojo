Write a program that adds two matrices. Given row-major `M × N` matrices `A` and `B`, compute the `M × N` matrix `C = A + B`, i.e. `C[i][j] = A[i][j] + B[i][j]`.

Element `(i, j)` of a row-major matrix with `N` columns is stored at index `i * N + j`. All three matrices live in GPU memory; `solve` receives device pointers.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `A` and `B` are inputs and must not be modified. Every element of `C` must be written.

## Constraints
- 1 ≤ M, N ≤ 10,000
- -1000.0 ≤ A[i][j], B[i][j] ≤ 1000.0
- Performance is measured with M = 4096, N = 6144
