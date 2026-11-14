## Overview
K-means alternates two steps for a fixed number of iterations. **Assign**: each point goes to its nearest centroid, `N x K x D` multiply-adds, the compute-heavy step. **Update**: each centroid becomes the mean of its points, a *segmented reduction* where a point's segment is its label, with only `K x D` outputs and `N x D` inputs. The assign step is arithmetic, the update step is a histogram that adds `D` numbers per point instead of one ([Puzzle 21](#/puzzles/p21_histogram)), and the usual reduction tools ([Puzzle 18](#/puzzles/p18_reduce_sum), [Puzzle 17](#/puzzles/p17_warp_sum)) apply.

This version is **integer arithmetic on purpose**, so that every correct solution is bit-identical and can be checked exactly (see the statement). That makes three details real: distances can be about `1.3e8`, more than a float represents exactly; a cluster's coordinate sum can exceed `2^31`; and the mean is a truncating integer division, whose result differs from a floor for negative sums.

## Approach 1: a thread per point, centroids in global memory, global atomics
### Intuition
Straight from the definition. One thread per point loops over the `K` centroids, reading each from global memory, keeps the first minimum (strict `<`, so ties go to the smaller index), writes the label, and adds the point's `D` coordinates to the global 64-bit sums with `atomicAdd`, plus one to the count. A second kernel divides (`K x D` threads, keeping the centroid of an empty cluster).

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N K D)` multiply-adds per iteration; `N (D + 1)` global atomics per iteration, all landing on only `K D + K` distinct addresses, so atomics on the same address are serialized by the memory system. Measured 63.6 ms for 10 iterations of the large problem (N = 2M, K = 64, D = 16), 51 ms for the small one (N = 1M, K = 8, D = 4, 20 iterations: little arithmetic, so the atomics dominate: 4M atomics per iteration onto 40 addresses). nsys puts all of the time in the one fused assign-and-accumulate kernel (6.97 ms per iteration against 0.73 ms for the best version's), so the distance loop and the atomics were not timed separately.

## Approach 2: centroids in shared memory, per-block partial sums
### Intuition
Two ideas, both from earlier problems.

1. *The centroids are small and every thread reads all of them*: copy the `K x D` ints into shared memory once per block. Pad each centroid to a multiple of 4 coordinates and read it as `int4`, with the point held in registers (zero-padded as well, so the padding adds 0 to every distance): one shared-memory load now serves four multiply-adds, and since all threads read the same address it is a broadcast.
2. *Privatize the reduction*: a block loops over a contiguous chunk of points (about 264 blocks in total, four per SM) and adds each point to **block-private sums in shared memory** (`atomicAdd` on shared memory is cheap, 32-bit is enough because a block's sums are at most `chunk x 1000`); at the end the block adds its `K x D` partial sums and `K` counts to the global 64-bit sums, a few thousand global atomics instead of `N (D + 1)`. The update kernel divides with 64-bit integer division and also clears the accumulators for the next iteration, so the whole iteration is two launches.

Ties use the same strict `<` as in approach 1, and an empty cluster keeps its centroid because the update only overwrites when the count is positive.

### Implementation
```include cuda/solution.cu
```

### Complexity
Same `O(N K D)` arithmetic. Reads the points once per iteration (`4 N D` bytes) and is limited by integer instruction throughput: 0.73 ms per iteration for N = 2M, K = 64, D = 16, i.e. 128 million point-centroid distances per iteration at about 8.8 T integer ops per second (counting 3 per coordinate). End to end it is 9x faster than approach 1 on the large problem and 67x on the small one. For the small problem (K = 8, D = 4) it is memory-bound (420 GB/s of the points).

## Performance on your GPU
```perf-table
```
The large benchmark is compute-bound (the points are 128 MB per iteration, 0.2 ms at DRAM speed, against 0.73 ms measured), the small one is bandwidth-bound.

## Common mistakes
- **Ties to the last index** (`<=` instead of `<`) or **resetting an empty cluster to 0** instead of keeping its centroid: Wrong Answer on Example 2, which has both.
- **Floor instead of truncating division** for negative sums: Wrong Answer on the first test with negative coordinates (5 of 16 tests pass before it).
- **32-bit coordinate sums**: fine for small clusters, wrong when one cluster collects 3 million points of 1000. Wrong Answer on that test (13 of 16 pass before it).
- **Float distances**: they are exact for small coordinates and wrong when two squared distances differ by less than the float spacing (above `2^24`). This variant passed all 16 original tests, including a 150,000-point test with distances up to `1.3e8`, because genuine near-ties are rare in random data; it fails only on the added "two centroids that differ by 1 in one coordinate" test (12 of 17 pass before it). Data has to be built to expose this kind of bug.
- **One iteration too few or too many**: Wrong Answer on Example 1 or on the first single-iteration test. **Not clearing the accumulators between iterations** (sums keep growing): Wrong Answer from the first multi-iteration test with several clusters. **Not copying `centroids_init` to the output first**: Wrong Answer.
- **Non-atomic updates of the block's shared sums** (`ssum[...] += p[j]`, a lost-update race): Wrong Answer on Example 1; a missing barrier after the shared-memory initialization: Wrong Answer on a mid-sized test.

## Going further
- Float k-means (the usual setting) needs a tolerance and cannot be checked exactly: near-ties go either way and the difference compounds over iterations. The structure of the solution is the same.
- For large `K` and `D` the distance computation is a matrix product: `||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2`, so the cross term is a GEMM ([Puzzle 16](#/puzzles/p16_matmul_tiled), tensor cores in [Puzzle 23](#/puzzles/p23_wmma_gemm)); libraries such as cuML and FAISS do exactly this.
- Triangle-inequality pruning (Elkan, Hamerly) skips most distance computations once the clusters stop moving; k-means++ initialization; mini-batch k-means for data that does not fit in memory ([Problem 104](#/arena/out-of-core-stats) is the out-of-core streaming pattern).
- Related: nearest-neighbour search ([Problem 62](#/arena/nearest-neighbor)), histograms with many bins ([Problem 40](#/arena/histogram)).
