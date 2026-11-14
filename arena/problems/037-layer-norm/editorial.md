## Overview
Layer normalization standardizes every row of an `M x N` matrix independently: subtract the row mean, divide by `sqrt(variance + eps)`, then apply the per-feature affine transform `gamma`, `beta`. Each row needs two reductions (mean, variance) and one elementwise pass. The mapping is the one from [Puzzle 14](#/puzzles/p14_row_sum): row-major rows are contiguous, so a warp or a block should own a row and its lanes should read consecutive addresses.

The part that this problem tests is **numerics**. The formula `var = E[x^2] - mean^2` is two accumulations and one subtraction, but when the data has a large mean compared to its spread (mean 4000 and standard deviation 1) both terms are ~1.6e7 while their difference is 1, and a float keeps only ~7 digits. The result is a variance that is off by several percent, or even negative. The robust alternatives: compute the mean first and then the sum of squared deviations (**two passes**), or use **Welford/Chan updates**, a single pass that merges `(count, mean, M2)` triples. The test with mean 4000 and standard deviation 1 distinguishes them.

## Approach 1: One thread per row
### Intuition
Thread `r` loops over its row three times (mean, centered squares, write). Correct and robust (two-pass), trivial to write.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Same work as any approach, but 32 neighbouring threads read addresses `N` floats apart, every access touches a different cache line, and only `M` threads exist. The serial float accumulation over a long row is also slightly less accurate than a tree.

## Approach 2: One block per row, two-pass variance
### Intuition
A 256-thread block per row. Each thread sums `x[j]` over a strided slice, a warp-shuffle plus shared-memory tree gives the row total (returned to **every** thread through shared memory, because all of them need the mean); the same reduction on `(x - mean)^2` gives the variance; a third loop writes `(x - mean) * rsqrt(var + eps) * gamma + beta`. The row is read from DRAM once and then served by L1/L2 for the second and third pass.

### Implementation
```include cuda/solution.cu
```

### Complexity
- DRAM traffic `8 * M * N` bytes (one read, one write; `gamma`/`beta` come from the cache), three passes over cached data, `M` blocks of 256 threads. Memory-bound.

## Approach 3: One pass with Welford/Chan statistics
### Intuition
Each thread runs Welford's update on its strided slice (`n`, `mean`, `M2`), and triples are merged pairwise with Chan's formula `delta = mean_b - mean_a; mean += delta * n_b / n; M2 += M2_b + delta^2 * n_a * n_b / n`. It reads the row only twice (statistics, then output) at the price of a division per element and a messier merge. On this GPU the extra arithmetic is hidden behind the memory time, so the two versions are equally fast.

### Implementation
```include cuda/alt_welford.cu
```

## Performance on your GPU
```perf-table
```
The matrix is 16384 x 2048 = 134 MB in and 134 MB out, beyond the L2. The two block-per-row versions run at 0.437 ms and 0.437 ms (614 GB/s, ~90% of the DRAM peak). The thread-per-row version takes 2.466 ms, 5.6 times slower: the uncoalesced access pattern is the entire difference.

## Common mistakes
- **`var = E[x^2] - mean^2`** in float: catastrophic cancellation on the "mean 4000, std 1" test (*Wrong Answer*).
- **Unbiased variance** (`/ (N - 1)`): wrong by a factor `N/(N-1)`; for `N = 1` it divides by zero (*Wrong Answer*).
- **`eps` outside the square root** (`1 / (sqrt(var) + eps)`): invisible while the variance is large, but the "tiny spread with eps = 1e-3" test exposes it (*Wrong Answer*).
- **Forgetting `beta`, or indexing `gamma`/`beta` by the row instead of the feature** (*Wrong Answer*).
- **A missing `__syncthreads()`** between the per-warp partial sums being written and the first warp reading them: the mean and variance come out wrong, and racecheck would flag the hazard (*Wrong Answer* here, or *Race Detected* when the data happens to hide it).
- **Reducing only inside a warp** and assuming `N <= 32`: the large-`N` tests fail (*Wrong Answer*).

## Going further
Layer norm appears twice in every transformer block; production kernels fuse it with the preceding residual add ([Fused Residual + RMSNorm](#/arena/fused-residual-rmsnorm)) and keep the row in registers so it is read from memory only once. [RMS Normalization](#/arena/rms-norm) drops the mean subtraction. The backward pass of layer norm needs two row-wise reductions plus column-wise reductions for `dgamma`/`dbeta`. Welford's algorithm is also the right tool for streaming statistics ([Streaming Stats](#/arena/streaming-stats)) where you cannot make two passes.
