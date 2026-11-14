## Overview
Batch normalization (training mode) normalizes every **column** of an `N x C` matrix over the `N` rows: `mean_c` and `var_c` over the batch, then `out = gamma_c * (x - mean_c) / sqrt(var_c + eps) + beta_c`. Compared with layer norm ([Layer Normalization](#/arena/layer-norm)) the roles of rows and columns swap, and that changes the whole optimization problem: the matrix is row-major, so a column is **strided** in memory, and in the benchmark the reduction axis is huge (262,144 rows) while the number of independent reductions is tiny (128 columns).

Two things follow. (1) Adjacent *threads* must own adjacent *columns*, so that in each row a warp reads 32 consecutive floats (128 bytes) and the loads coalesce. (2) With only 128 columns you cannot give each column to one thread: the reduction down the rows has to be **split across many blocks**, so it becomes a multi-block reduction with partial results per column ([Puzzle 18](#/puzzles/p18_reduce_sum) in 2D). The numerics are those of layer norm: use a centered second pass (or Welford) for the variance, since `E[x^2] - mean^2` collapses when the mean is large (the test with column mean 1000 and standard deviation 1).

## Approach 1: One thread per column
### Intuition
Thread `c` loops down its column three times: sum, centered squares, then the normalised writes. Loads are coalesced across the warp (thread `c` and `c + 1` read adjacent floats of the same row), the code is the direct translation of the definition, and for a wide matrix (thousands of columns) it is a reasonable kernel.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `16 * N * C` bytes (three reads and a write, minus cache hits). But only `C` threads exist: with `C = 128` that is 4 warps on a GPU that can run 66 x 48 warps, and each thread executes a loop of 262,144 iterations, three times. The GPU is almost entirely idle.

## Approach 2: A 2D grid, partial sums per row chunk, three kernels
### Intuition
Blocks of 32 x 8 threads: `threadIdx.x` picks a column (a warp reads one 128-byte row segment), `threadIdx.y` picks one of 8 interleaved rows; `blockIdx.x` selects a group of 32 columns and `blockIdx.y` one of `R` row chunks (R is chosen so that the grid has ~1024 blocks). Three kernels with the same shape:
1. `col_sum`: every thread sums its rows; the 8 row lanes are added through a tiny shared array; the block writes one partial sum per column into `part_sum[R][C]`.
2. `col_sqdev`: first each block adds the `R` partials of its 32 columns to get the mean (a few hundred bytes, from L2), then accumulates `(x - mean)^2` the same way into `part_sq[R][C]`.
3. `normalize`: each block adds the partials again to get `mean` and `1/sqrt(var + eps)` for its 32 columns (kept in shared memory together with `gamma * inv` and `beta`), then writes `(x - mean) * scale + shift` for its rows.

The partial arrays are tiny (`R x C` floats) and are served by L2. Each of the three kernels streams the matrix once, so DRAM traffic is `16 * N * C` bytes: three reads and one write.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work `O(N * C)`, traffic `16 * N * C` bytes, and about 1024 blocks of 256 threads in flight in every kernel. The partial-sum combine costs `R` loads per column per block, negligible next to the rows streamed.

## Performance on your GPU
```perf-table
```
N = 262,144 rows and C = 128 columns: 134 MB, three reads plus one write. The 2D-grid version takes 0.912 ms (588 GB/s of useful traffic by the 16-byte-per-element formula, ~87% of the DRAM peak). Thread-per-column needs 75.564 ms, **82.8 times slower**: its tiny thread count is the whole story. The picture depends entirely on the shape. The same 134 MB matrix timed with other shapes (measured separately, the same two kernels): 1024 rows x 32768 columns takes 0.96 ms for the 2D-grid version and 1.00 ms for thread-per-column (about equal: with 32K columns there are enough threads); 8192 x 4096 takes 0.94 ms against 3.0 ms; 65536 x 512 takes 0.95 ms against 20.6 ms; 262144 x 128 takes 1.16 ms against 77 ms in that standalone run. The 2D-grid version is insensitive to the shape, which is the point of splitting the reduction axis.

## Common mistakes
- **`E[x^2] - mean^2` for the variance**: in float, with column means of 1000 it loses all digits (*Wrong Answer* on the large-mean test).
- **Threads along the rows instead of along the columns** (`threadIdx.x` indexing rows): every warp load then touches 32 different cache lines, an order of magnitude slower; the code is still correct.
- **Missing column guard** when `C` is not a multiple of 32: the extra threads read and write outside their row (*Memory Error*, or *Wrong Answer* from a neighbour's data).
- **Forgetting the `__syncthreads()`** before the 8 row lanes are added through shared memory (*Race Detected*, or a wrong sum).
- **Dropping rows**: a grid-stride loop with the wrong bound or fixed `R` chunks that do not cover `N` loses data (*Wrong Answer*).
- **`eps` outside the root, `gamma` indexed incorrectly** (*Wrong Answer*; the tiny-variance test shows the `eps` placement).
- **Scratch not sized for the problem**: a partial buffer sized for the benchmark overruns on the 20,000-column test (*Memory Error*).

## Going further
Real batch norm also keeps running statistics for inference, and its backward pass needs the same style of column reductions (`sum(dy)` and `sum(dy * x_hat)` per channel). In NCHW image tensors the reduced axes are `N`, `H` and `W`, which is a different strided pattern. When the same kernel is applied to channels-last data it becomes exactly this problem. Frameworks typically fuse the statistics into one pass with Welford's update and use atomics or a second tiny kernel for the cross-block merge.
