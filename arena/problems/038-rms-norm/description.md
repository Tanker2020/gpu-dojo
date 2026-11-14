Write a program that applies **RMS normalization** (the normalization used by LLaMA-style transformers) to every row of an `M × N` row-major matrix `X` (element `(i, j)` at `X[i * N + j]`):

`ms_i = (1/N) · Σ_j X[i][j]²`

`output[i][j] = X[i][j] / sqrt(ms_i + eps) · gamma[j]`

`gamma` is a per-feature vector of length `N` shared by all rows, and `eps` (a float) is added inside the square root. Unlike layer normalization the mean is **not** subtracted, so each row needs a single reduction (the sum of squares).

The result is compared with `|got − expected| ≤ 1e-5 + 2e-4 · |expected|` against a double-precision reference. The tests include rows of zeros (the output must be 0, not NaN), rows of tiny values where `eps` dominates the mean of squares, and rows with values in the thousands.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` must be written; `input` and `gamma` must not be modified.
## Constraints
- 1 ≤ M, N ≤ 200,000
- M × N ≤ 100,000,000
- -10,000.0 ≤ X[i][j] ≤ 10,000.0
- 0.5 ≤ gamma[j] ≤ 1.5 in the tests
- 1e-8 ≤ eps ≤ 1e-2
- Performance is measured with M = 16384 and N = 2048
