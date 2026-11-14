Write a program that computes a **matrix-vector product** `y = A · x`. `A` is an `M × N` row-major matrix (element `(i, j)` at `A[i * N + j]`), `x` has `N` elements and `y` has `M`:

`y[i] = sum over j of A[i * N + j] * x[j]`

Matrix-vector multiplication (GEMV) has no data reuse of `A`: every matrix element is used exactly once, so the kernel is bound by how fast you can stream `A` from memory. The result is compared with a tolerance (absolute 1e-3 plus relative 1e-4), so any summation order is accepted.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `A` and `x` must not be modified. Every element of `y` must be written.
## Constraints
- 1 ≤ M, N ≤ 100,000
- M × N ≤ 100,000,000
- -1.0 ≤ A[i][j], x[j] ≤ 1.0
- Performance is measured with M = 16384 and N = 4096
