## Overview
The integral image `out[y][x] = sum of in[0..y][0..x]` is a 2D inclusive prefix sum, and it is **separable**: scan every row, then scan every column of the result (the order does not matter). Each pass is a 1D scan of the kind from [Puzzle 13](#/puzzles/p13_prefix_sum_blocks) and [Prefix Sum](#/arena/prefix-sum), but the two passes want different thread mappings:

- **Row pass.** A row is contiguous, so a block should own a row and walk along it. Rows longer than the block are processed in chunks, with a running carry between chunks.
- **Column pass.** Walking down a column is strided, but a warp of 32 neighbouring columns reads 32 neighbouring floats of one row: coalesced. The trap is parallelism: `W` independent columns are few threads for a GPU (4096 columns is 128 warps for 66 multiprocessors), so each column must be split into row chunks that are scanned in parallel and stitched together with offsets.

Why bother? Once you have the table, any rectangle sum is four lookups (see [Range Sum Queries](#/arena/range-sum-queries) for the 1D version).

## Approach 1: one thread per row, then one thread per column
### Intuition
The serial scan is trivial, so run one per row and then one per column.

### Implementation
```include cuda/naive.cu
```

### Complexity
Work `O(HW)`, but the depth of each pass is a serial chain of `W` or `H` additions with only `H` or `W` threads in flight. The row pass is also uncoalesced: in each step the 32 threads of a warp touch 32 different rows (it relies on the L1 cache to reuse the cache lines in the following steps). It reads and writes the data once for the rows and once for the columns, but at a fraction of the bandwidth.

## Approach 2: block per row, thread-per-column pass
### Intuition
Fix the row pass (coalesced, parallel inside the row with shuffles), keep the simple column pass.

### Implementation
```include cuda/alt_thread_per_column.cu
```

### Complexity
The row pass reaches DRAM speed; the column pass still has one serial chain of `H` steps per column and only `W` threads, which is why the wide (1024 x 16384) image, with many columns, is much closer to the best kernel than the square one.

## Approach 3: block per row, chunked column pass
### Intuition
A block of 32 x 16 threads takes 32 neighbouring columns and cuts each into 16 row chunks. Phase 1: every thread sums its chunk. The 16 chunk sums of a column go to shared memory, and the offset of chunk `k` is the sum of the chunks above it. Phase 2: every thread scans its chunk again, starting at that offset, and writes the result in place. This is the classic reduce-then-scan structure, with the "block" being a column strip; the second read of the chunk comes from the L2 cache because the chunk was touched moments ago.

### Implementation
```include cuda/solution.cu
```

### Complexity
Work `O(HW)`, depth `O(W/512 * log 32 + H/16)`. Traffic is about 8 bytes per element for the row pass and 12 for the column pass (two reads, one write), but the benchmark's GB/s figure counts only the 8 bytes a perfect single-pass scan would need.

## Performance on your GPU
```perf-table
```
4096 x 4096: the solution takes 0.504 ms, the thread-per-column variant 1.362 ms (2.7 times slower) and the fully serial one 1.874 ms (3.7 times slower). 1024 x 16384: 0.428 ms, 0.582 ms and 2.248 ms. The solution moves about 20 bytes per element in 0.504 ms, i.e. close to the 672 GB/s DRAM limit (the reported 266 GB/s counts 8 bytes per element). A single-pass 2D scan (look-back over tiles, as in [Prefix Sum](#/arena/prefix-sum)) could approach the 8-byte figure.

## Common mistakes
- **Forgetting the carry between chunks of a row** (or adding only the running total and not the warps before you): everything is right up to column 511 and wrong after it. The tests include `W = 511, 512, 513`, 1000 and 1001. *Wrong Answer*.
- **No offsets between row chunks in the column pass**: each chunk restarts at zero (visible even on the 2 x 3 example's second row). *Wrong Answer*.
- **An exclusive scan** (subtracting the element) instead of an inclusive one: `out[0][0]` must equal `in[0][0]`. *Wrong Answer*.
- **Chunk size by truncation**: `H / 16` instead of `ceil(H / 16)` drops the last rows when `H` is not a multiple of the chunk count. *Wrong Answer*.
- **No guard for the columns past `W`**: the last strip reads and writes the next row's first elements. *Wrong Answer* (it corrupts neighbours; no crash).
- **Missing `__syncthreads()`** between writing the chunk sums or warp totals and reading them. *Wrong Answer* on larger sizes (the race is data-dependent; `racecheck` also sees it).
- **Float accumulation order** is not a bug: the tolerance is 1e-4 relative, the inputs are non-negative and a float scan of 16 million values of 0..1 stays well within it. With signed data and cancellation you would compare against a bound proportional to the sum of absolute values instead.

## Going further
Integral images are also computed in one pass with a decoupled look-back over 2D tiles, and a transpose-based variant (scan rows, transpose, scan rows, transpose back) uses only the row kernel at the price of two transposes ([Matrix Transpose](#/arena/matrix-transpose)). The same separable trick gives the box blur ([Gaussian Blur](#/arena/gaussian-blur) for the weighted version). Related: [Prefix Sum](#/arena/prefix-sum), [Segmented Prefix Sum](#/arena/segmented-prefix-sum), [Range Sum Queries](#/arena/range-sum-queries).
