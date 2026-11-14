## Overview
Each pixel is an independent escape-time iteration kept entirely in registers: no memory reads, one store per pixel. The cost is data-dependent: pixels outside the set exit after a few iterations, pixels inside run to `max_iter`. A warp runs until its slowest lane finishes (*divergence*), so how the 32 lanes of a warp are laid out over the image matters in principle ([Puzzle 7](#/puzzles/p07_blocks_2d) for the 2D launch).

## Approach 1: Flat 1D mapping
### Intuition
Pixel index `k = row * W + col` from a 1D grid; a warp covers 32 consecutive pixels of one row (a thin horizontal strip).

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work: sum over pixels of the iteration count, each iteration about 6 FLOP; one store per pixel (`4 * W * H` bytes).

## Approach 2: 2D blocks of 16x16
### Intuition
A warp covers two rows of 16 pixels (a square-ish patch). Neighbouring pixels have similar iteration counts, so lanes finish at similar times and fewer slots are wasted.

### Implementation
```include cuda/solution.cu
```

### Complexity
- The same work; the only difference is how much of the warp is idle during the long tail of iterations.

## Performance on your GPU
```perf-table
```
3072 x 2048 with `max_iter` 1000 over the classic window. Measured: 2D blocks 0.786 ms, flat mapping 0.827 ms: within a few percent (the 1D strip is just as coherent because the image's regions are large relative to a warp). `perf` is therefore off. The real wins are algorithmic: Mariani-Silver border tracing, periodicity checking, and dynamic load balancing between SMs for zoomed views.

## Common mistakes
- **Off-by-one in the count** (counting the final failing test, or starting at 1): every escaping pixel differs. *Wrong Answer*.
- **Pixel corner instead of centre** (`col` instead of `col + 0.5`): a half-pixel shift changes many boundary pixels. *Wrong Answer*.
- **Escape test with `sqrt`** or a different radius: same set but different counts at equality; small differences are tolerated, a different radius is not.
- **Swapping `W` and `H`** in the index: *Wrong Answer* on non-square images.
- **Using `double`** for the iteration: the chaotic boundary then disagrees with the float reference in more than 1% of the pixels on deep views.

## Going further
The checker tolerates 1 % of the pixels differing because fused multiply-add (the GPU's default contraction) rounds differently from the CPU reference, and the escape-time map amplifies a 1-ulp difference near the set's boundary. Production fractal renderers use perturbation theory with a high-precision reference orbit to zoom beyond the limits of float and double.
