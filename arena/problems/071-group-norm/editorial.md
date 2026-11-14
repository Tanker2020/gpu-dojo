## Overview
Group normalization splits the `C` channels of a sample into `G` groups and normalizes each group to zero mean and unit variance over **all** of its elements (channels × spatial positions), then applies a per-channel scale `gamma` and shift `beta`. `G = 1` is layer norm over the whole sample, `G = C` is instance norm. Diffusion models and detectors use it because it does not depend on the batch size.

In NCHW layout a group is a **contiguous run** of `(C/G)·S` floats, so this is just a row-wise normalization like [Layer Norm](#/arena/layer-norm) with long rows, with one twist: `gamma` and `beta` are indexed by the **channel** of an element (`group_start + offset / S`), not by its position in the row. The other hazard is numerical: the variance. See [Puzzle 14](#/puzzles/p14_row_sum) and [Puzzle 22](#/puzzles/p22_softmax) for the reduction building blocks.

## Approach 1: one thread per group
### Intuition
Each (sample, group) is independent. Give it to a thread that makes three serial passes (mean, variance, normalize).

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N·C·S)` work, 3 reads + 1 write per element in the ideal case, but the 32 threads of a warp read runs that are `(C/G)·S` floats apart (nothing is coalesced), and only `N·G` threads exist (1,024 and 2,048 in the benchmarks, a small fraction of what the GPU can run). 12 to 19 times slower than the solution.

## Approach 2: one block per group, three passes (the solution)
### Intuition
A 256-thread block takes a group. The threads stride over the run (coalesced, `float4` when the group size is a multiple of 4), reduce with warp shuffles plus an 8-entry shared array. Pass 1 computes the mean. Pass 2 computes the variance as the mean of `(x - mean)²`: this **two-pass** formula is numerically safe even when `|mean| ≫ std`. Pass 3 normalizes; for each element the channel is `c0 + i / S`, and when four elements of a `float4` straddle a channel boundary each one looks up its own `gamma`/`beta`. Passes 2 and 3 re-read the group, which sits in the L1/L2 caches after pass 1 (a group is 64 KB in the first benchmark, 32 KB in the second), so DRAM sees one read and one write.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(N·C·S)` work, 8 bytes of DRAM traffic per element. The three `block_sum` reductions cost a handful of barriers per block.

## Approach 3: one pass for the statistics (shifted sums)
### Intuition
Accumulate `Σ(x - c)` and `Σ(x - c)²` in a single pass, with `c` a shift (the group's first element); then `mean = c + Σ(x - c)/n` and `var = Σ(x - c)²/n - (Σ(x - c)/n)²`. The shift makes the subtraction safe: the terms are of the order of the standard deviation, not of the mean.

### Implementation
```include cuda/alt_single_pass_stats.cu
```

### Complexity
Two passes over the data instead of three (statistics, then normalize). On this GPU it makes no measurable difference (0.272 ms against 0.269 ms) because the re-reads come from cache. It only helps when the group no longer fits in the cache. **Without** the shift (`c = 0`, the classic `E[x²] - E[x]²`) it fails the test with values around 1000 ± 1 (see below).

## Performance on your GPU
```perf-table
```
`(32, 128, 4096, G = 32)`: the block-per-group solution takes 0.269 ms (498 GB/s counted at 8 bytes per element; its groups of 64 KB are twice the size of the second case, so the re-reads come from L2 rather than L1 more often), the shifted single-pass kernel 0.272 ms, the thread-per-group kernel 5.05 ms (19 times slower). `(64, 256, 1023, G = 32)` (odd `S`: a group has 8,184 floats, a multiple of 4, but channel boundaries fall inside the `float4` vectors): 0.221 ms (606 GB/s), 0.222 ms and 2.63 ms (11.8 times).

## Common mistakes
- **`E[x²] − E[x]²` in float.** With values around 1000 and standard deviation 1 the two terms are about 10⁶ and differ by 1; float has 7 digits, so the difference is rubbish (and may even be negative → NaN). The test "values around 1000 ± 1" gives errors of 0.6 per element for the unshifted single-pass kernel. *Wrong Answer*.
- **Unbiased variance** (`n - 1`) or the mean divided by `S` instead of the group size: *Wrong Answer*, the first example.
- **`eps` outside the square root** (`1 / (sqrt(var) + eps)`): small error with default eps, large with `eps = 0.1`, which one test uses. *Wrong Answer*.
- **Indexing `gamma`/`beta` by position in the group** (`i % (C/G)`) or forgetting the group's channel offset `g·(C/G)`: *Wrong Answer*, the second example (two groups, different gamma/beta).
- **Assuming a `float4` stays inside one channel.** When `S` is not a multiple of 4 a vector can contain elements of two channels; using the first channel for all four is *Wrong Answer* (the test with `S = 5` and `S = 33` catches it).
- **Using `float4` when the group size is not a multiple of 4** (testing `C % 4` instead of `(C/G)·S % 4`): misaligned loads. *Runtime Error*.
- **Reusing the shared reduction array without a barrier** (mean and variance reductions back to back): a slow warp overwrites an entry another thread is still summing. Racecheck reports it: *Race Detected* (the outputs may still be right).
- **Launching one block per sample** instead of per (sample, group) leaves most groups unwritten. *Wrong Answer*.

## Going further
Real implementations use Welford's algorithm or Chan's pairwise merging so that a single pass is also stable, split a very large group over several blocks (partial `(count, mean, M2)` triples combined in a second kernel), and fuse the SiLU activation that always follows a GroupNorm in diffusion U-Nets. With channels-last layout the groups are no longer contiguous and the reduction becomes a column-wise one. Related: [Layer Norm](#/arena/layer-norm), [Batch Norm](#/arena/batch-norm), [RMS Norm](#/arena/rms-norm).
