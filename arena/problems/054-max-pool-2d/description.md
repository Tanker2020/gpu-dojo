Write a program that applies **2D max pooling** to a batch of feature maps.

`input` has shape `N × C × H × W` (batch, channels, height, width), stored row-major: element `(n, c, y, x)` is at `input[((n·C + c)·H + y)·W + x]`. Every channel plane is pooled independently with a square window of side `K`, stride `S` and `P` rows and columns of padding on each side. The output has shape `N × C × OH × OW` with

`OH = (H + 2P − K) / S + 1` and `OW = (W + 2P − K) / S + 1` (integer division, rounding down).

Output element `(n, c, i, j)` is the maximum of `input[n][c][y][x]` over all `y` in `[i·S − P, i·S − P + K)` and `x` in `[j·S − P, j·S − P + K)` **that lie inside the image** (`0 ≤ y < H`, `0 ≤ x < W`). The padding does not take part: it behaves like `−∞`, not like `0`, so a window over negative values returns a negative maximum. With `P ≤ K − 1` every window contains at least one real pixel.

Pooling is a staple of CNNs; computationally it is a stencil with a `max` instead of a sum, so it is bandwidth-bound for small windows and a lesson in boundary handling for all of them. The result is compared exactly (a maximum of floats is exact).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `N·C·OH·OW` floats and is uninitialized when `solve` is called; `input` must not be modified.
- Windows that stick out of the image are clipped to the image; padding never contributes a value.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ N, C; 1 ≤ H, W; N · C · H · W ≤ 70,000,000
- 1 ≤ K ≤ 15, 1 ≤ S ≤ 15, 0 ≤ P ≤ K − 1, and H + 2P ≥ K, W + 2P ≥ K (so OH, OW ≥ 1)
- -1000.0 ≤ input ≤ 1000.0
- Performance is measured with a 8 × 32 × 512 × 512 input (K = 3, S = 2, P = 1), a 4 × 16 × 1024 × 1024 input (K = 2, S = 2, P = 0) and a 2 × 16 × 1024 × 1024 input (K = 7, S = 1, P = 3)
