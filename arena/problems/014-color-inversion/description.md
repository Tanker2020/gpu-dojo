Write a program that inverts the colours of an image **in place**. The image has `H` rows and `W` columns of pixels, stored row-major with 4 bytes per pixel in the order red, green, blue, alpha. For every pixel, replace each of R, G, B by `255 - value`. The **alpha byte must not change**.

The image buffer is device memory (`uint8_t*`, 4 * H * W bytes). The same buffer is the input and the output.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- The buffer is allocated with `cudaMalloc`, so it is at least 256-byte aligned: reading it as `uchar4` or `uint32_t` is allowed.
- The output is compared exactly, including every alpha byte.

## Constraints
- 1 ≤ H, W ≤ 10,000
- Every byte is in [0, 255]
- Performance is measured with H = 6000, W = 4000
