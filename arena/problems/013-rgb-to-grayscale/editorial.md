## Overview
Grayscale conversion is a per-pixel weighted sum of three adjacent floats, so it is an elementwise kernel with a 3:1 gather inside each thread. Everything is about the layout: the channels are *interleaved* (array-of-structures), so pixel `p` starts at float `3p`. See [Puzzle 7](#/puzzles/p07_blocks_2d) for the 2D launch.

## Approach 1: One thread per pixel
### Intuition
Thread `(row, col)` computes `p = row * W + col`, loads the three floats `rgb[3p..3p+2]`, forms the weighted sum and stores `gray[p]`. A warp covers 32 consecutive pixels = 96 contiguous input bytes, so loads are coalesced even though each thread reads three separate floats (the three load instructions together cover a contiguous range, and the L1 cache serves the interleaved accesses). Using `size_t` for `p` is cheap insurance against 32-bit overflow on huge images.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: 3 multiplies and 2 adds per pixel. Traffic: `16 * H * W` bytes (12 loaded, 4 stored). Arithmetic intensity about `5 / 16` FLOP per byte: memory-bound.

## Performance on your GPU
```perf-table
```
The 4096 x 4096 benchmark moves 268 MB, well above the 48 MB L2. Measured here: 0.427 ms, 629 GB/s against a ~672 GB/s peak. A straightforward one-thread-per-pixel kernel is already at the hardware limit, so this problem is not performance-graded.

## Common mistakes
- **Planar indexing** (`rgb[p]`, `rgb[p + H*W]`, `rgb[p + 2*H*W]`): treats the data as separate colour planes. *Wrong Answer*: the example with pure red/green pixels exposes it at once.
- **Wrong channel order or weights** (BGR, or `0.33` each): *Wrong Answer*.
- **Guarding only one dimension**, or swapping `H` and `W` in the guard or index: out-of-bounds access on non-square images. *Wrong Answer* or *Memory Error*; the `1 x 7`, `5 x 1` and `33 x 65` tests cover it.
- **`3 * p` overflowing `int`** for images beyond about 700 million pixels: not reachable here, but `size_t` costs nothing.
- **Integer division / truncation**: writing the weights as `0.299` is fine, `299 / 1000` is `0`. *Wrong Answer*.

## Going further
Colour-space conversions (RGB to YUV, HSV, Lab) are all per-pixel affine or nonlinear maps of this form. Real image pipelines convert the data to a planar or vectorized layout (`float4`, padded RGBA) first, because reading three scattered floats per thread is the one inefficiency of this kernel; the pitfalls of interleaved layouts return in Image Flip and Color Inversion.
