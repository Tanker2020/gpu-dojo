## Overview
The direct N-body sum is the classic compute-bound GPU workload: `N` bodies, every pair interacts, `N^2` interactions of about 20 flops each, and the data are tiny (16 bytes per body). The question is how to keep the arithmetic units fed. Per interaction the thread needs the other body's `(x, y, z, m)`; if every thread fetched it from global memory, memory instructions would compete with the math. All threads in a block need the **same** `j`-bodies at the same time, which is the pattern shared memory tiling (or a broadcast through the cache) serves well: this is the tiling of [Puzzle 16](#/puzzles/p16_matmul_tiled) with the "rows" and the "columns" being the same list of bodies.

Details that matter:
- **Softening.** The denominator is `(|d|^2 + eps^2)^(3/2)` with `eps > 0`, so two bodies at the same place give a finite (zero) force, and the `j = i` term is `0 * finite = 0` with no special case. This is also why the test with every body at the same point is not special.
- **Arithmetic.** `1 / (r2 * sqrtf(r2))` costs a square root and a division; with `ri = rsqrtf(r2)` the cube is `ri * ri * ri`: one fast reciprocal square root and two multiplies.
- **Padding.** When `N` is not a multiple of the tile, the missing bodies of the last tile must have mass 0, so they add exactly nothing.

## Approach 1: one thread per body, bodies read from global memory
### Intuition
Thread `i` loops over all `j`, loading `pos[j]` as a `float4` each iteration, with `sqrtf` and a division.

### Implementation
```include cuda/naive.cu
```

### Complexity
`N^2` interactions of ~20 flops. Each interaction also issues one 16-byte global load (the same address for all threads of a warp, a broadcast served by the L1), so there is one load per ~20 flops: the load/store unit is busy and every load has to travel through the L1 pipeline. The `sqrtf` plus division adds a long dependent chain.

## Approach 2: the same loop with `rsqrtf`
### Intuition
Keep the global-memory loop but use the cheaper inverse square root, to separate the effect of the arithmetic from that of the memory path.

### Implementation
```include cuda/alt_global_rsqrt.cu
```

### Complexity
Same loads as approach 1 with fewer arithmetic instructions: 5.637 ms against 10.148 ms on 65,536 bodies. The remaining gap to the tiled kernel is the memory path.

## Approach 3: shared-memory tiles, one body per thread
### Intuition
A block of 256 threads loads 256 bodies per step into shared memory (one coalesced `float4` per thread), synchronizes, and every thread accumulates the 256 interactions of its own body from the tile (all threads read the same entry at the same time: a broadcast without bank conflicts), synchronizes again, and moves on. The inner loop is unrolled by 8 and the accumulators stay in registers.

### Implementation
```include cuda/solution.cu
```

### Complexity
`N^2` interactions; global traffic only `16 * N * (N / 256)` bytes (every block streams the body list once), and shared-memory reads of one `float4` per interaction. It reaches 19667 GFLOP/s by the problem's 20-flop count, about 45 percent of the roughly 44 TFLOP/s FP32 peak (the 20-flop count is itself a convention): each interaction needs an `rsqrtf`, which runs on the special-function units at a small fraction of the FMA rate.

## Approach 4: two bodies per thread
### Intuition
Each thread owns two bodies, so one shared-memory read feeds two interactions (register blocking).

### Implementation
```include cuda/alt_two_bodies.cu
```

### Complexity
Half the shared-memory reads per interaction, but also half as many threads: on 16,384 bodies there are only 64 blocks for 66 multiprocessors and some of them are idle (and 65,536 bodies already show a small loss), which is why this one is slower (0.531 ms against 0.327 ms on the clustered case). Register blocking is a real optimization when `N` is large enough to fill the GPU.

## Performance on your GPU
```perf-table
```
65,536 bodies: the tiled solution takes 4.368 ms (19667 GFLOP/s by the 20-flop count), the global-memory loop with `rsqrtf` 5.637 ms and the plain naive version 10.148 ms (2.3 times slower). 16,384 clustered bodies: 0.327 ms against 2.030 ms (6.2 times). Everything here is compute- or issue-bound, so the numbers do not depend on how the bodies are distributed. Honest note: the benefit of shared-memory tiling on this GPU is moderate (about 1.3 times over a global-memory loop that already uses `rsqrtf`), because the L1 cache serves broadcast loads well; the larger part of the naive kernel's loss is the square-root-and-divide arithmetic.

## Common mistakes
- **Padding the last tile with real data** (mass 1, or reading `pos[j]` beyond the array): extra mass at the origin changes every force (*Wrong Answer*), an unguarded read goes out of bounds (*Memory Error*, although every output is right).
- **Skipping the tail tile** (`base + 256 <= N`): bodies `256*k .. N-1` never act on anything. Tests with `N = 33, 255, 257` and `N = 4099` hit it. *Wrong Answer*.
- **Missing `__syncthreads()`** before the tile is overwritten (a fast thread loads the next tile while others still read this one) or after it is loaded: *Wrong Answer* on the larger tests (racecheck also reports it).
- **A wrong power**: `(r2)^(3/2)` is `r2 * sqrt(r2)`; using `rsqrt(r2)^2` gives the 2D law. Using `eps` where `eps^2` belongs. *Wrong Answer* (the first example).
- **A sign mistake in `d`**: bodies repel instead of attracting. *Wrong Answer*.
- **Forgetting the mass of the source body** (or using the mass of body `i`). *Wrong Answer*.
- **No store guard** for the last block: writes past `acc`, caught by the harness canary as *Wrong Answer*.

## Going further
Real N-body codes avoid the O(N^2) sum with trees (Barnes-Hut) or fast multipole methods and use a time integrator (leapfrog) around this force kernel; the direct sum remains the inner kernel for near neighbours. Molecular dynamics adds cutoffs and neighbour lists. The same tiled all-pairs pattern appears in kernel density estimation, attention scores and [Pairwise Distance](#/arena/pairwise-distance-aos); the all-pairs "nearest" version is [Nearest Neighbor](#/arena/nearest-neighbor).
