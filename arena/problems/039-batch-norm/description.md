Write a program that applies **batch normalization in training mode** to an `N × C` row-major matrix `X` (element `(n, c)` at `X[n * C + c]`): `N` samples (rows) with `C` features (columns). The statistics are computed **per column, over the `N` rows**:

`mean_c = (1/N) · Σ_n X[n][c]`, `var_c = (1/N) · Σ_n (X[n][c] − mean_c)²` (the *biased* variance, divided by `N`)

`output[n][c] = gamma[c] · (X[n][c] − mean_c) / sqrt(var_c + eps) + beta[c]`

`gamma` and `beta` are per-column vectors of length `C`; `eps` (a float) is added to the variance inside the square root. (Running statistics and momentum are not part of this problem.)

The result is compared with `|got − expected| ≤ 1e-2 + 1e-3 · |expected|` against a double-precision reference. The tests include columns whose mean is large compared with their spread (mean 1000, standard deviation 1): computing the variance as `E[x²] − mean²` loses all significant digits there and fails. A column with identical values has variance 0 and must produce exactly `beta`.

Notice the shape of the problem: the reduction runs *down the columns* of a row-major matrix, so the natural per-thread loop is strided, and the benchmark has few columns (128) but a huge number of rows (262,144).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` must be written; `input`, `gamma` and `beta` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine.
## Constraints
- 1 ≤ N, C ≤ 1,000,000
- N × C ≤ 100,000,000
- -10,000.0 ≤ X[n][c] ≤ 10,000.0
- 0.5 ≤ gamma[c] ≤ 1.5, -1.0 ≤ beta[c] ≤ 1.0 in the tests
- 1e-8 ≤ eps ≤ 1e-2
- Performance is measured with N = 262,144 and C = 128
