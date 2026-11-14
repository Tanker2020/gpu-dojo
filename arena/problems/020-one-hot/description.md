Write a program that **one-hot encodes** integer class labels. Given `N` labels `labels[i]` in `[0, C)`, produce the `N × C` float matrix (row-major, element `(i, j)` at `out[i * C + j]`) with

`out[i * C + j] = 1.0` if `j == labels[i]`, otherwise `0.0`.

One-hot targets are the input of classification losses and embedding-by-matmul layers. The matrix is mostly zeros, so this is a pure write-bandwidth problem: `4 * N * C` bytes leave the GPU for only `4 * N` bytes read.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `labels` must not be modified. Every element of `out` must be written, including every zero.
- All labels are valid (`0 ≤ labels[i] < C`). Results are compared exactly.
## Constraints
- 1 ≤ N ≤ 10,000,000
- 1 ≤ C ≤ 4096
- N × C ≤ 200,000,000
- 0 ≤ labels[i] < C
- Performance is measured with N = 500,000 and C = 128
