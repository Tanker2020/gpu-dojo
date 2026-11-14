Write a program that applies **layer normalization** to every row of an `M × N` row-major matrix `X` (element `(i, j)` at `X[i * N + j]`):

`mean_i = (1/N) · Σ_j X[i][j]`, `var_i = (1/N) · Σ_j (X[i][j] − mean_i)²` (the *biased* variance, divided by `N`)

`output[i][j] = (X[i][j] − mean_i) / sqrt(var_i + eps) · gamma[j] + beta[j]`

`gamma` and `beta` are per-feature vectors of length `N`, shared by all rows. `eps` (a float) is added to the variance inside the square root.

The result is compared with `|got − expected| ≤ 1e-2 + 1e-3 · |expected|` against a double-precision reference. The tests include rows whose mean is large compared with their spread (mean 4000, standard deviation 1): computing the variance as `E[x²] − mean²` loses almost every significant digit there and fails. A row of identical values has variance 0 and must produce exactly `beta`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` must be written; `input`, `gamma` and `beta` must not be modified.
- Accumulate in float (the tolerance is built for that) but use a numerically sound formula for the variance.
## Constraints
- 1 ≤ M, N ≤ 200,000
- M × N ≤ 100,000,000
- -10,000.0 ≤ X[i][j] ≤ 10,000.0
- 0.5 ≤ gamma[j] ≤ 1.5, -1.0 ≤ beta[j] ≤ 1.0 in the tests
- 1e-8 ≤ eps ≤ 1e-2
- Performance is measured with M = 16384 and N = 2048
