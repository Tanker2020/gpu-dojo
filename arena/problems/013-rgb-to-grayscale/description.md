Write a program that converts a colour image to grayscale. The image has `H` rows and `W` columns of pixels and is stored as interleaved floats in row-major order: pixel `(row, col)` has index `p = row * W + col`, and its red, green and blue values are `rgb[3p]`, `rgb[3p + 1]` and `rgb[3p + 2]`. The output is one float per pixel:

`gray[p] = 0.299 * R + 0.587 * G + 0.114 * B`

(the ITU-R BT.601 luma weights; they sum to 1). All arrays live in GPU memory; `solve` receives device pointers.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `rgb` is an input and must not be modified. Every element of `gray` must be written.
- The result is compared with a tolerance (absolute 1e-5 plus relative 1e-5).

## Constraints
- 1 ≤ H, W ≤ 10,000
- 0.0 ≤ rgb[i] ≤ 1.0
- Performance is measured with H = W = 4096
