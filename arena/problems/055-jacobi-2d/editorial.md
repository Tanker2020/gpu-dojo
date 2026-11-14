## Overview
A Jacobi iteration is a 5-point stencil: each interior cell becomes the average of its four neighbours, read from the **previous** grid, and the border is a fixed boundary condition. Two things make it interesting on a GPU:

1. **Two buffers and parity.** You cannot update in place (a cell would see some neighbours already updated; that is Gauss-Seidel, a different method with a different answer), and `in` is const. So iterations ping-pong between two grids, and you must arrange that the final grid lands in `out` whatever the parity of `T`. The easy way: count backwards from the last launch.
2. **Traffic per iteration.** One iteration does 4 additions and a multiply per cell but moves 8 bytes per cell. At `T` iterations the grid crosses DRAM `T` times. Iterations depend on each other, but only locally, so a tile of the grid can run several iterations while it sits in shared memory. That idea (temporal blocking, with a "ghost zone" or halo) turns `S` iterations into one trip through DRAM.

This builds on the tiling of [Puzzle 8](#/puzzles/p08_shared_reverse) and the neighbour reads of [Puzzle 9](#/puzzles/p09_pooling); compare [2D Convolution](#/arena/conv2d), a stencil without the iteration.

## Approach 1: one launch per iteration
### Intuition
One thread per cell. Launch `T` times, swapping source and destination, copy the border cells unchanged. Choose the destination of launch `t` as `out` when `T - 1 - t` is even and the scratch buffer otherwise, so the last launch writes `out`.

### Implementation
```include cuda/naive.cu
```

### Complexity
`T` launches, each moving `8 * H * W` bytes, so `8 * H * W * T` bytes in total and 4 flops per 8 bytes: far below the machine balance, hence bandwidth-bound. For grids that fit the 48 MB L2 cache (a 1024 x 1024 float grid is 4 MB) the traffic stays on chip and this version is quite fast; for a 64 MB grid every iteration goes to DRAM.

## Approach 2: several iterations per launch in shared memory
### Intuition
A block loads a 64 x 64 tile into shared memory, applies `S = 4` iterations to that tile (two shared buffers), and writes the middle. After one iteration the outermost ring of the tile is wrong (its neighbours are outside the tile), after two the outer two rings, and so on, so after `S` iterations the cells at distance `>= S` from the tile edge are exact. The output tile is therefore `(64 - 2S)^2 = 56 x 56`; neighbouring blocks recompute the halo overlap (about 23% redundant work, which is cheap next to the traffic saved). Cells that are on the grid border stay fixed inside the tile, and cells outside the grid are also marked fixed so they never feed values to real cells. Each of the 1024 threads owns 2 x 2 cells, so the tile is 4 times larger than the thread block. The last launch runs `T - S * (L - 1)` iterations, so any `T` works, and again the destination of each launch is chosen backwards from the last one.

### Implementation
```include cuda/solution.cu
```

### Complexity
`ceil(T / S)` launches, about `8 * H * W * T / S * 1.3` bytes of traffic (halo overlap on the loads), and the shared-memory traffic is `5` accesses per cell-iteration. I tried `S = 2, 3, 6` with a 32 x 32 tile: `S = 4` was best there, and the 64 x 64 tile with 2 x 2 cells per thread was clearly better than the 32 x 32 tile (4.9 ms against 9.2 ms on the large grid). More iterations per launch means more redundant halo work; fewer means more DRAM trips. Going further would use registers for the stencil (a sliding column window) and `cp.async`.

## Performance on your GPU
```perf-table
```
4096 x 4096, `T = 64`: the solution takes 4.558 ms, the per-iteration version 15.031 ms (3.3 times slower; the GB/s figures count 8 bytes per cell and iteration, so the solution's 1885 GB/s "effective" is far above the DRAM peak of ~672 GB/s: the traffic really is that much smaller). 1024 x 1024, `T = 400`: the grid lives in the L2 cache, the naive kernel pays only launch overhead and L2 bandwidth (2.300 ms), and the solution is faster (1.777 ms) because it needs 4 times fewer launches. Both benchmarks count for the tier.

## Common mistakes
- **Updating the border** (including it in the averaging): the first example already fails. *Wrong Answer*.
- **Wrong buffer parity**: the result stays in the scratch buffer and `out` is never written (the harness shows its fill pattern, "never written?"), or the wrong iteration's grid is written. *Wrong Answer*. Tests use `T = 0, 1, 2, 3, 4, 5, 37, 64`, even and odd.
- **`T = 0`**: no launch happens, `out` stays uninitialized. Copy the input. *Wrong Answer*.
- **A last launch that still does `S` iterations** when `T` is not a multiple of `S`: too many iterations. *Wrong Answer*.
- **A halo that is too small** (output tile larger than `TILE - 2S`): cells at the tile edge use stale values; or writing the whole tile instead of its middle. *Wrong Answer* (seen on the tests with several tiles).
- **Missing `__syncthreads()`** between iterations in shared memory: a thread reads a neighbour that is still the old value. *Wrong Answer* (the 3 x 4 example, the race is visible even there).
- **Updating in place** (one buffer, read and write the same grid): racy and not Jacobi. *Wrong Answer* on large grids, where the race shows (tiny grids can be lucky).

## Going further
Temporal blocking is the technique behind fast stencil libraries and it generalizes (trapezoids, diamonds, wavefronts) to wider stencils and 3D grids. Real solvers also use red-black Gauss-Seidel, multigrid or conjugate gradients, which converge in far fewer iterations than Jacobi. Related: [2D Convolution](#/arena/conv2d), [Gaussian Blur](#/arena/gaussian-blur), [2D Max Pooling](#/arena/max-pool-2d).
