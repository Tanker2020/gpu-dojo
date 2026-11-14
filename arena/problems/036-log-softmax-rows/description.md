Write a program that computes the **log-softmax** of every row of an `M × N` row-major matrix `X` (element `(i, j)` at `X[i * N + j]`):

`output[i][j] = X[i][j] − log( sum over k of exp(X[i][k]) )`

The log-sum-exp must be evaluated stably: subtract the row maximum `m` before exponentiating, `log(sum exp(x − m)) + m`. The tests contain rows with values near ±1000, where `exp` overflows and where entries lie 2000 below the maximum (log-softmax ≈ −2000, but softmax underflows to exactly 0, so computing `log(softmax(x))` yields `−inf`).

Outputs are compared with `|got − expected| ≤ 1e-4 + 1e-4 · |expected|`. Log-softmax is what a classifier's loss uses (cross-entropy is `−log_softmax[label]`), and it is the numerically safe way to get log-probabilities.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- Every element of `output` must be written; `input` must not be modified.
## Constraints
- 1 ≤ M, N ≤ 200,000
- M × N ≤ 100,000,000
- -1000.0 ≤ X[i][j] ≤ 1000.0
- Performance is measured with M = 16384 and N = 4096
