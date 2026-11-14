## Overview
A Gaussian blur smooths an image with a kernel whose weights fall off from the centre. The 2D weight `w[dy] * w[dx]` **factors** into a product of two 1D weights, so the filter is *separable*: a horizontal 1D pass followed by a vertical 1D pass gives the same result with `2 * (2R + 1)` multiplies per pixel instead of `(2R + 1)^2` (62 instead of 961 at the largest radius). This is how every image library implements Gaussian blur, and it is the first stage of edge and feature detectors.

The clamp-to-edge border rule needs care in two places. It is applied **to each coordinate separately**, however far out (with R = 15 on a 5 x 6 image, almost every tap lands on an edge pixel and the same pixel is used many times: not reflection, not wrap-around). And because the clamp acts on one coordinate at a time it commutes with the separable split: row-clamped-then-column-clamped equals the 2D clamp, so separable and direct versions agree exactly (up to rounding). Related: [2D Convolution](#/arena/conv2d), which does the general `KH x KW` kernel with a shared tile and constant memory.

## Approach 1: the 2D formula, literally
### Intuition
One thread per pixel, a double loop over `dy, dx` in `[-R, R]`, each tap clamps both coordinates, reads the pixel and the weights `w[dy+R]`, `w[dx+R]` from global memory.

### Implementation
```include cuda/naive.cu
```

### Complexity
- `(2R+1)^2` taps per output (961 at R = 15), each with two clamps and three global loads. At R = 3 (49 taps) the L1 keeps it within 4x of the best; at R = 15 it falls to 150 useful GFLOP/s.

## Approach 2: two separable passes through global memory
### Intuition
Horizontal pass: `tmp[y][x] = sum_d w[d+R] * image[y][clamp(x+d)]`. Vertical pass: `out[y][x] = sum_d w[d+R] * tmp[clamp(y+d)][x]`. Because the clamp commutes with the split, the result equals the 2D formula. Two simple kernels and an `H x W` temporary.

### Implementation
```include cuda/alt_two_pass.cu
```

### Complexity
- `2(2R+1)` taps per pixel, a big algorithmic win at large R. Traffic: read the image, write `tmp`, read `tmp`, write `out` = **16 bytes per pixel** plus cache misses on the vertical taps (a warp reads one pixel from each of `2R+1` rows, all hits after the first pass over the neighbourhood).

## Approach 3: one fused kernel with shared-memory tiles
### Intuition
Do both passes inside one block so the intermediate image never goes to DRAM. A block of 256 threads produces a `32 x 64` tile of the output: (1) load the `(32 + 2R) x (64 + 2R)` input tile, halo included, into shared memory, **clamping the coordinates while loading** (so the border rule is applied exactly once, here); (2) horizontal pass over all `32 + 2R` rows of the tile into a second shared buffer (`(32 + 2R) x 64` floats); (3) vertical pass from that buffer to the output. Weights sit in constant memory (copied device-to-device), shared arrays are sized from `R` (at most 39 KB, under the 48 KB static limit). The halo rows are filtered redundantly by neighbouring blocks, which costs `2R / 32` extra horizontal work.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic **8 bytes per pixel** (read once, write once) plus halo overlap. For R = 3 the kernel is memory-bound at 595 GB/s. For R = 15 it does `2 * 31 + halo` FMAs per pixel and becomes compute-bound at 3092 GFLOP/s (counting `4 * (2R+1)` flops per pixel).

## Performance on your GPU
```perf-table
```
6144 x 6144, R = 3: the fused kernel takes 0.508 ms (595 GB/s), the two-pass version 1.070 ms (2.1 times slower: twice the traffic) and the 2D formula 1.834 ms (3.6 times slower). 4096 x 4096, R = 15: 0.673 ms, 0.981 ms for two passes (1.5 times slower) and 13.850 ms for the 2D loops (20.6 times slower): the separable trick is worth a factor of 15 at the largest radius.

## Common mistakes
- **Not clamping (or clamping only one side)**: with `max(.., 0)` but no upper clamp the loads run past the end of a row into the next row, and past the end of the image on the last row (*Wrong Answer*, *Memory Error*).
- **Wrapping or reflecting instead of clamping** (`(x + W) % W`): the border pixels differ from the specification (*Wrong Answer* on the small-image tests).
- **Assuming the weights are symmetric** and using `w[R - d]` for `w[R + d]`, or indexing the horizontal and the vertical pass differently from the formula: the tests use asymmetric weights (*Wrong Answer*).
- **Clamping once for a radius larger than the image** (e.g. reflecting once): R = 15 on a 5 x 6 image needs the edge pixel repeated up to 15 times.
- **Missing `__syncthreads()`** between loading the tile and the horizontal pass, or between the two passes (*Race Detected* / *Wrong Answer*).
- **Shifted tile**: an off-by-one in the shared-memory offset of the horizontal window reads the neighbouring pixel's value (*Wrong Answer*).
- **Forgetting the weights copy** to constant memory in this call (stale weights from the previous test, *Wrong Answer*).

## Going further
Real pipelines use the same decomposition for any separable filter (box, Sobel, Gabor). For large sigma the cost is still linear in the radius: recursive (IIR) Gaussian approximations make it independent of the radius, and a box blur can be computed with a running sum in `O(1)` per pixel ([Prefix Sum](#/arena/prefix-sum) and the integral image give the 2D version). Downsampling in between (an image pyramid) is how scale-space detectors compute a very wide blur cheaply.
