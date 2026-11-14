Write a program that converts a 4-D tensor of floats from **NCHW** layout (the PyTorch default: batch, channels, height, width) to **NHWC** layout (channels last, the layout used by tensor-core convolutions and most image libraries).

`in` holds `N · C · H · W` floats; element `(n, c, h, w)` is at `in[((n·C + c)·H + h)·W + w]`. `out` has the same number of floats; element `(n, h, w, c)` goes to `out[((n·H + h)·W + w)·C + c]`. Nothing is computed; every element is only moved, so the check is bit-exact. Throughput is graded against a tuned implementation, so the memory access pattern matters.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `in` and `out` do not alias. All device pointers are at least 16-byte aligned.
- `N · C · H · W` fits in a signed 32-bit integer but is large enough that products like `N · C · H · W · 4` do not: use 64-bit arithmetic for byte offsets.

## Constraints
- 1 ≤ N, C ≤ 65,535; 1 ≤ H, W; N · C · H · W ≤ 134,217,728
- Performance is measured with (N, C, H, W) = (32, 64, 128, 128), (256, 512, 16, 16) and (8, 3, 1024, 1024)
