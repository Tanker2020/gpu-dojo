Write a program that **binarizes** an 8-bit grayscale image. Given `N` pixels `image[i]` (values 0..255) and a threshold `T`, produce

`out[i] = 255` if `image[i] > T`, otherwise `0`.

The comparison is strictly greater than. The image is treated as a flat array of `N` bytes (the 2D shape does not matter). Thresholding is the first step of many classical vision pipelines (segmentation, OCR, masks), and a neat exercise in how little work a byte-sized elementwise kernel does per byte moved.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `image` must not be modified. Every element of `out` must be written. Results are compared exactly.
## Constraints
- 1 ≤ N ≤ 200,000,000
- 0 ≤ T ≤ 255
- Performance is measured with N = 100,000,000 and T = 128
