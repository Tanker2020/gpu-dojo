Write a program that flips an image horizontally (mirrors it left to right). The image has `H` rows and `W` columns of pixels with `C` interleaved 8-bit channels per pixel, stored row-major: pixel `(row, col)` occupies the `C` bytes starting at byte `(row * W + col) * C`.

The output image has the same size. Output pixel `(row, col)` must equal input pixel `(row, W - 1 - col)`, with all `C` channel bytes of that pixel kept in their original order.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `image` is an input and must not be modified. Every byte of `out` must be written. `image` and `out` do not overlap.
- The output is compared exactly.

## Constraints
- 1 ≤ H, W ≤ 10,000
- 1 ≤ C ≤ 4
- Every byte is in [0, 255]
- Performance is measured with H = 4096, W = 6144, C = 3
