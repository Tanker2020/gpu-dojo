Compute `y = A · x` where `A` is an `M × N` sparse matrix in **CSR** (compressed sparse row) format and `x` is a dense vector of `N` floats.

CSR stores only the `nnz` nonzero entries. Row `r` owns the entries at positions `row_ptr[r] … row_ptr[r+1] − 1` of the arrays `col_idx` (column of each entry) and `values` (the entry itself). `row_ptr` has `M + 1` entries, `row_ptr[0] = 0` and `row_ptr[M] = nnz`. Within a row the column indices are distinct and ascending. Then

`y[r] = Σ_{j = row_ptr[r]}^{row_ptr[r+1]−1} values[j] · x[col_idx[j]]`

A row with no entries gives `y[r] = 0`. Row lengths are very uneven in the tests: most rows have fewer than 12 entries, but a few rows have tens of thousands.

Because the order of the additions is not fixed, results are compared with a tolerance: `|y − expected| ≤ 1e-3 + 1e-4 · |expected|`, where `expected` is accumulated in double precision.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, cuSPARSE, ...) are not allowed.
- `y` has `M` floats and is *uninitialized*: every element must be written, including those of empty rows. `nnz` can be 0.
- Inputs are not modified.

## Constraints
- 1 ≤ M ≤ 10,000,000
- 1 ≤ N ≤ 10,000,000
- 0 ≤ nnz ≤ 100,000,000
- -1.0 ≤ values[i], x[i] ≤ 1.0 in the tests
- Performance is measured with M = 2,000,000, N = 1,000,000 (about 13 million nonzeros)
