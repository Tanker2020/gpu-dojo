Write a program that transposes a matrix. The input is a `rows × cols` matrix stored row-major (element `(i, j)` is at `input[i * cols + j]`). The output is the `cols × rows` matrix with `output[j * rows + i] = input[i * cols + j]`.

The matrix is generally *not* square, and its dimensions are not multiples of any convenient block size. This is a pure data-movement problem: the interesting part is how efficiently you move it.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `input` and `output` do not overlap. Every element of `output` must be written.
- Results are compared exactly (no arithmetic is involved).

## Constraints
- 1 ≤ rows ≤ 20,000
- 1 ≤ cols ≤ 20,000
- rows × cols ≤ 100,000,000
- Performance is measured with rows = 8192, cols = 6144
