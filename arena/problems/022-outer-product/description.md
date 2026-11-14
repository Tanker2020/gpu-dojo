Write a program that computes the **outer product** of two vectors: given `u` (`M` floats) and `v` (`N` floats), produce the `M × N` matrix (row-major, element `(i, j)` at `out[i * N + j]`) with

`out[i * N + j] = u[i] * v[j]`

Each output is a single product, so the result is bit-exact and compared **exactly**. The input is tiny and the output is large: the question is how efficiently you write an `M × N` matrix.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `u` and `v` must not be modified. Every element of `out` must be written.
## Constraints
- 1 ≤ M, N ≤ 20,000
- M × N ≤ 100,000,000
- -100.0 ≤ u[i], v[j] ≤ 100.0
- Performance is measured with M = N = 8192
