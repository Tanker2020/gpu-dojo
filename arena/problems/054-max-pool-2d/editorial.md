## Overview
Max pooling is a stencil whose "sum of weighted neighbours" is replaced by a `max`. Every output looks at a `K x K` window of its own channel plane, windows start `S` pixels apart, and the image border is padded with `-infinity` (padding is never a value, so a negative maximum stays negative). That gives two things to get right and one to optimise:

- **Correctness at the border.** The window `[i*S - P, i*S - P + K)` can stick out on every side. Clamp it to the image once instead of testing each tap; the padding then costs nothing. Because `P <= K - 1` every window keeps at least one real pixel, so the maximum is always a real value.
- **Output size.** `OH = (H + 2P - K) / S + 1` with integer division: pixels that do not fill a last window are simply dropped.
- **Data reuse.** With `S < K` neighbouring windows overlap, so each pixel is loaded about `(K/S)^2` times. For small windows the cache hides it and the kernel is limited by DRAM; for `K = 7, S = 1` it is not hidden and the loads dominate.

If you did [Puzzle 9 (pooling)](#/puzzles/p09_pooling) this is the same operation with stride, padding and a batch of planes; compare [2D Convolution](#/arena/conv2d), whose window is read the same way but multiplied by weights.

## Approach 1: one thread per output over a flat index
### Intuition
The textbook mapping: thread `idx` owns output element `idx`, recovers `(plane, i, j)` with a modulo and two divisions, and loops over the `K x K` taps with a bounds test on both coordinates for each tap.

### Implementation
```include cuda/naive.cu
```

### Complexity
`N*C*OH*OW*K*K` loads and compares, `4*N*C*(H*W + OH*OW)` bytes of unavoidable DRAM traffic. The divisions and the per-tap tests are integer work next to every load. For `K = 2, S = 2` there is no reuse at all and for `K = 3, S = 2` the L1 cache absorbs it, so this kernel already reaches the DRAM limit on those; it falls behind exactly when the windows are large and overlapping (the `K = 7` case below).

## Approach 2: a 2D grid, windows clamped once
### Intuition
Use `blockIdx.z` for the plane and a 2D block over `(OW, OH)`, so no division is needed, and compute `h0, h1, w0, w1` (the window clipped to the image) once; the inner loops are then two plain loops over real pixels.

### Implementation
```include cuda/alt_per_output.cu
```

### Complexity
Same loads as approach 1 but no per-tap test and no divisions. It is clearly better than the flat kernel for `K = 7` (0.955 ms against 1.609 ms), but every pixel is still loaded `K*K/(S*S)` times (49 for `K = 7, S = 1`).

## Approach 3: share the horizontal work between neighbouring windows
### Intuition
`max` over a square window is the `max` over its rows of the `max` of each row's segment. A thread therefore owns one output column and `R = 8` consecutive output rows and walks the input rows these windows cover **once**. For each input row it computes the horizontal maximum `hm` over `[w0, w1)` (`K` loads) and folds `hm` into every one of the `R` outputs whose window contains that row (a handful of register `max` operations). With `S = 1` a row belongs to up to `K` windows, so the number of loads per output drops from `K*K` to about `K * (R + K - 1) / R`. The padding is still just the clamped bounds, and `best[r]` starts at `-infinity`.

### Implementation
```include cuda/solution.cu
```

### Complexity
Global traffic is the same as before; the loads per output fall roughly by `K / S` for `S < K`, and the loads that remain are coalesced row segments that the L1 serves. For `K = 3, S = 2` or `K = 2, S = 2` nothing changes (the kernel is DRAM-bound at about 619 GB/s), for `K = 7, S = 1` it removes most of the load traffic.

## Performance on your GPU
```perf-table
```
The two small-window benchmarks are memory-bound: all three kernels take 0.542 ms (`K = 3, S = 2`, 619 GB/s) and 0.542 ms (`K = 2, S = 2`), the same DRAM-limited time, because this GPU's large L1 caches and its 48 MB L2 absorb the overlap. The honest conclusion is that for those shapes the flat naive kernel is already optimal. Only the large overlapping window (`K = 7, S = 1, P = 3`, 2 x 16 x 1024 x 1024) separates them: 0.495 ms for the row-sharing kernel, 0.955 ms for the clamped per-output kernel (1.9 times slower) and 1.609 ms for the flat kernel (3.3 times slower). The runtime your submission is scored on is the geometric mean of the three benchmarks, so the naive version lands one tier below.

## Common mistakes
- **Treating the padding as 0**: correct while the window contains a positive number, wrong as soon as the whole window is negative. The tests include all-negative images and a `P = K - 1` corner window with a single real pixel. *Wrong Answer*.
- **Clamping one side only** (for example `min(j*S + K, W)` instead of `min(j*S - P + K, W)`): the right edge or the padded windows come out wrong, or read past the row. *Wrong Answer*.
- **Rounding the output size up** (`ceil` instead of floor), or forgetting that the last incomplete window is dropped: the output array is the wrong size and every row is shifted. *Wrong Answer*.
- **Windows one tap too large** (`<=` instead of `<`): includes a neighbour that must not take part. *Wrong Answer* (usually on the very first example).
- **No guard on the partial blocks** at the bottom/right edge or when `OH` is not a multiple of `R`: writes past the end of `out`. The harness canary reports it as *Wrong Answer* with an out-of-bounds write.
- **Plane stride from the output size** (`plane * OH * OW` for the input): all planes after the first read the wrong data. *Wrong Answer*.
- **Swapping `i` and `j`** in the index decomposition: *Wrong Answer*.

## Going further
Frameworks fuse pooling with the preceding convolution or activation to save a round trip through DRAM; a pooling layer on its own is nearly always bandwidth-bound. Average pooling uses the same structure with a sum (and a division by the number of real pixels if padding is excluded). Max pooling in training also needs the position of the maximum for the backward pass, which turns this into a small arg-max problem (see [Row Argmax](#/arena/row-argmax)). Related: [2D Convolution](#/arena/conv2d), [Gaussian Blur](#/arena/gaussian-blur) (a separable window).
