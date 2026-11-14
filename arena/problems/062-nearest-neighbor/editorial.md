## Overview
Brute-force nearest neighbour compares every query with every point: `Q * P` squared distances, each `3D` flops, followed by an arg-min. Two properties shape the GPU solution:

1. **Reuse.** Every query needs the same `P` points. If a block's threads each own a query, they all read the same point at the same time, which shared memory serves as a broadcast with no bank conflict (a tile of points is loaded once and used by all the block's queries).
2. **Parallelism.** `Q` may be small. With 64 queries and 4 million points a thread-per-query kernel launches 64 threads, 0.1% of what the GPU can run. The point list itself must be split among blocks, which then need a second step to combine their partial answers.

The arg-min needs a tie rule, because the coordinates are small integers (squared distances are exact, ties do occur): the lowest point index wins. Scanning in ascending order with a *strict* `<` gives it for free in a serial scan, and the merge of partial results has to preserve it: the chunks are in index order, so replacing only on a strictly smaller distance keeps the earliest chunk on ties. If you did [Top-K](#/arena/top-k) you already know that "arg-min with a deterministic tie" is the reduction with a pair `(value, index)`; this is the same reduction over a different axis.

Relevant puzzles: [16 (tiled matmul)](#/puzzles/p16_matmul_tiled) for the tile idea and [10 (dot product)](#/puzzles/p10_dot_product) for the distance.

## Approach 1: one thread per query, points straight from global memory
### Intuition
Thread `q` loops over all points, computes the distance, keeps `(best, index)`.

### Implementation
```include cuda/naive.cu
```

### Complexity
`Q * P * D` loads of a coordinate plus the same number of subtracts, all from global memory (a broadcast through L1 within a warp). For `Q = 16384` the GPU is filled and the kernel is issue-bound; for `Q = 64` only two warps exist and each of them walks 4 million points sequentially.

## Approach 2: tiles of points in shared memory, one thread per query
### Intuition
Query coordinates live in registers (padded with zeros up to 1, 2, 4, 8, 16 or 32 coordinates, which does not change any distance, so the distance loop unrolls completely). A block loads 4096 floats of points at a time into shared memory, and its 128 threads each scan the tile.

### Implementation
```include cuda/alt_no_split.cu
```

### Complexity
Shared-memory reads are broadcasts, so the arithmetic is the cost: ~`3D` flops per pair. On the large benchmark it is only 1.1 times slower than the final solution. On the few-queries benchmark it is a single block: 54.061 ms instead of 0.419 ms.

## Approach 3: also split the point list among blocks, then merge
### Intuition
Use a 2D grid: query tiles in x, point chunks in y. Each block scans its chunk and writes one `(distance, index)` per query. A second tiny kernel merges the chunks of each query in order. The number of chunks is chosen so that the grid has about 8 blocks per multiprocessor even for a handful of queries; for 16,384 queries it is 5 chunks of about 52,000 points, for 64 queries it is 528 chunks.

### Implementation
```include cuda/solution.cu
```

### Complexity
Work unchanged, `O(P * Q * D)`; extra traffic `8 * chunks * Q` bytes for the partial results, negligible. Parallelism: `ceil(Q/128) * chunks` blocks. This is the standard "split-K" idea (as in [GEMM](#/arena/gemm) with large K) applied to an arg-min.

## Performance on your GPU
```perf-table
```
Q = 16,384, P = 262,144, D = 8 (4.3 billion pairs): the solution takes 6.689 ms (15411 GFLOP/s by the 3D-flop count), the unsplit tiled kernel 7.305 ms, and the global-memory kernel 83.881 ms (12.5 times slower). Q = 64, P = 4,000,000, D = 3: 0.419 ms against 54.061 ms (one block, 129.1 times slower) and 658.573 ms for the naive kernel (1572.5 times slower): there is simply nothing running in parallel. The scored time is the geometric mean of the two benchmarks.

## Common mistakes
- **`<=` instead of `<`** when updating the best candidate: the highest index among equal distances wins. The first example has a tie. *Wrong Answer*.
- **Merging the chunks with `<=`, or in reverse order**: the tie rule breaks only across chunk boundaries, so it shows only on tests with several chunks and many ties (the `0..3` coordinate tests). *Wrong Answer*.
- **A tail tile that ignores the end of the chunk** (always `TP` points): reads and scores points that are not part of this chunk or beyond the array. *Wrong Answer*.
- **Dimensions beyond the unrolled size** (`D = 16, 32` handled by a kernel for 8): the extra coordinates are never compared. *Wrong Answer*.
- **Missing `__syncthreads()`** before overwriting the tile: a fast thread overwrites points that slower threads are still reading. The outputs can be right by luck on a given GPU, but `racecheck` reports it: *Race Detected* (this is the verdict the variant got, with all 14 tests passed).
- **Returning the distance instead of the index**, or the index within a chunk instead of the global index: *Wrong Answer*.
- **No guard on the query tail**: threads of the last query tile write partial results beyond the arrays. *Wrong Answer*.

## Going further
Real systems avoid brute force with spatial indexes (k-d trees, ball trees, grids) or approximate methods (inverted files, product quantization, graph indexes like HNSW), see the library-style problems [Vector Index](#/arena/vector-index) and [Top-K](#/arena/top-k) for k > 1. For floating-point data, brute force is turned into a matrix multiplication: `|p - q|^2 = |p|^2 + |q|^2 - 2 p.q`, so the `-2 p.q` part runs on tensor cores ([Matmul FP16](#/arena/matmul-fp16)); the price is that near-ties become numerically fragile, which is why this problem uses integers. Related: [Pairwise Distance](#/arena/pairwise-distance-aos), [N-Body Forces](#/arena/n-body-forces).
