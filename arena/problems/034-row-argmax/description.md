Write a program that finds, for every row of an `M × N` row-major matrix `A` (element `(i, j)` at `A[i * N + j]`), the **column index of the row's maximum**, and stores it in `output[i]`.

If the maximum of a row occurs more than once, return the **smallest** column index. Values are compared as floats (no `NaN`s or infinities in the tests; rows may be entirely equal, entirely negative, or contain the maximum many times).

The result is an index, so it is compared exactly. This is the same reduction as [Argmax](#/arena/argmax), done `M` times; the interesting question here is how to map threads onto rows.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` (M ints) must be written; `input` must not be modified.
## Constraints
- 1 ≤ M, N ≤ 200,000
- M × N ≤ 100,000,000
- -1,000,000.0 ≤ input[i][j] ≤ 1,000,000.0 (finite)
- Performance is measured with M = 16384 and N = 4096
