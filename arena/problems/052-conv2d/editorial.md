## Overview
A 2D convolution slides a small kernel over an image: `out[i][j] = sum image[i+u][j+v] * kern[u][v]`. Each output needs `KH * KW` multiply-adds on a window of the image, and neighbouring windows overlap almost completely. That makes it a **data-reuse problem**: the image must be read once, not `KH * KW` times, and the tiny kernel must be read for free. If you did [1D Convolution (valid)](#/arena/conv1d-valid) and [Puzzle 11](#/puzzles/p11_conv1d), this is the same idea in two dimensions, with an image tile (plus halo) in shared memory.

This is the "valid" mode: no padding, the output is `(H-KH+1) x (W-KW+1)`. The kernel is **not flipped** (cross-correlation, as in every deep-learning framework); the tests include asymmetric kernels so a flip is caught. Two regimes: a small kernel on a huge image is memory-bound (read 4 bytes, write 4), a 31 x 31 kernel is compute-bound (961 FMAs per output).

## Approach 1: one thread per output, straight from global memory
### Intuition
Thread `(i, j)` loops over `u, v` and reads `image[i+u][j+v]` and `kern[u][v]`. The accesses are tidy (a warp reads a contiguous row segment) and the caches are big, so it works.

### Implementation
```include cuda/naive.cu
```

### Complexity
- `2 * KH * KW` flops per output but **two loads per FMA** (pixel and weight), all served by L1/L2: the LSU/L1 throughput limits it, far from the FP32 peak. For 5 x 5 it stays within about 2x of the best kernel (the 8192-square image streams through DRAM once, the other loads are cache hits); for 31 x 31 it is far behind.

## Approach 2: weights in constant memory
### Intuition
Every thread of a warp reads the same weight at the same time: that is the access pattern constant memory broadcasts in one cycle. Copy the (device-resident) kernel with `cudaMemcpyToSymbol(..., cudaMemcpyDeviceToDevice)` before the launch; the pixel loads stay as they were.

### Implementation
```include cuda/alt_constant_memory.cu
```

### Complexity
- Halves the loads per FMA (one pixel load, no weight load). Still `KH * KW` global/L1 reads per output.

## Approach 3: shared-memory tile, constant weights, 4 outputs per thread
### Intuition
A block of 16 x 16 threads produces a `16 x 64` tile of outputs. It loads the `(16 + KH - 1) x (64 + KW - 1)` input tile **once**, with coalesced row reads and zero-fill at the image border, into dynamic shared memory (at most 46 x 95 floats = 17 KB). Each thread computes four horizontally adjacent outputs and slides a 4-wide **register window** along the shared row: for each weight it executes four FMAs and loads *one* new pixel (the other three are shifted from the previous step). Shared-memory loads per FMA: 0.25, weights from constant memory (broadcast).

### Implementation
```include cuda/solution.cu
```

### Complexity
- Global traffic `4 * (H*W + OH*OW)` bytes (the halo adds about `(KH + KW) / tile` overlap). For small kernels the kernel is at the DRAM limit; for 31 x 31 it is FMA-issue-bound at 15145 GFLOP/s, a third of the FP32 peak. Ways to go further: more outputs per thread (2D register blocking), splitting the kernel into rows held in registers.

## Performance on your GPU
```perf-table
```
8192 x 8192 image, 5 x 5 kernel (memory-bound): the solution takes 0.896 ms, 599 GB/s; the constant-memory kernel is 1.5 times slower and the global-memory one 1.6 times slower (L1 is large on this GPU, which keeps the naive version closer than you might expect). 4096 x 4096 image, 31 x 31 kernel (compute-bound): the solution takes 2.098 ms (15145 GFLOP/s); constant memory alone gives 7.982 ms (3.8 times slower) and the global-memory kernel 11.569 ms (5.5 times slower).

## Common mistakes
- **Flipping the kernel** (true convolution, `kern[KH-1-u][KW-1-v]`) or transposing its index (`kern[u * KH + v]` instead of `kern[u * KW + v]` on a non-square kernel): *Wrong Answer*.
- **A halo that is too small or too large**: the tile must hold `TH + KH - 1` rows and `TW + KW - 1` columns; one column short and the rightmost outputs read stale shared memory (*Wrong Answer*).
- **Missing `__syncthreads()`** after loading the tile: a thread starts computing before its neighbours have loaded their part (*Race Detected* or *Wrong Answer*).
- **Unguarded stores** for the partial blocks at the bottom/right edge: writes beyond `out` (*Wrong Answer* from the canary, *Memory Error*), and a wrong output width (`W` instead of `W - KW + 1`) as the row stride.
- **Using stale constant memory**: forgetting to copy this call's kernel to the `__constant__` array (the previous test's weights, or zeros, are used; *Wrong Answer*).
- **Mixing the output size and the image size** in the tile bounds (`OW` vs `W`): off-by-`KW-1` errors on the last tile.

## Going further
CNN libraries do not run convolutions like this: they lower them to GEMM (`im2col`, or implicit GEMM that builds the patches on the fly) to use tensor cores, use Winograd or FFT transforms for small and large kernels, and handle channels and batches (the kernel here is single-channel; real layers sum over input channels, which multiplies the compute by `C_in`). Related problems: [Separable Blur (Gaussian)](#/arena/gaussian-blur) exploits a kernel that factors into two 1D passes to turn `KH * KW` operations per pixel into `KH + KW`.
