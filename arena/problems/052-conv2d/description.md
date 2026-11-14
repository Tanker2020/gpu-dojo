Write a program that convolves a single-channel image with a small kernel using the **valid** mode: the kernel is only applied where it fits entirely inside the image.

`image` is `H × W` and `kern` is `KH × KW`, both row-major floats. The output has `(H − KH + 1) × (W − KW + 1)` entries:

`out[i][j] = sum over u in [0, KH) and v in [0, KW) of image[i + u][j + v] · kern[u][v]`

(The kernel is **not** flipped: this is the "convolution" of deep-learning frameworks, i.e. cross-correlation. `out[i][j]` is stored at `out[i * (W − KW + 1) + j]`.)

Convolutions are the core of image processing and of CNNs. The kernel is small and shared by every output, the image is large, and neighbouring outputs read almost the same pixels, so the problem is about data reuse: shared memory for the image tile, constant memory or registers for the weights. Results are compared with a double-precision reference with an absolute tolerance of `1e-3` plus a relative tolerance of `1e-4`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `(H − KH + 1) · (W − KW + 1)` floats and is uninitialized when `solve` is called; `image` and `kern` must not be modified.
- Allowed trick: `cudaMemcpyToSymbol(symbol, kern, bytes, 0, cudaMemcpyDeviceToDevice)` copies the device-resident kernel into constant memory.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ KH ≤ H ≤ 16,384, 1 ≤ KW ≤ W ≤ 16,384, H · W ≤ 70,000,000
- 1 ≤ KH, KW ≤ 31
- -1.0 ≤ image, kern ≤ 1.0 in most tests
- Performance is measured with an 8192 x 8192 image and a 5 x 5 kernel, and with a 4096 x 4096 image and a 31 x 31 kernel
