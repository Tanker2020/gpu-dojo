## Overview
RMSNorm (used by LLaMA, Mistral, Gemma and most recent LLMs) is layer norm without the mean: `out = x / sqrt(mean(x^2) + eps) * gamma`. Dropping the mean removes one of the two reductions, so each row needs a **single** reduction (the sum of squares) and one elementwise pass. The mapping question is the same as in [Layer Normalization](#/arena/layer-norm) and [Puzzle 14](#/puzzles/p14_row_sum): rows are contiguous, so a block or a warp should own a row and consecutive lanes should read consecutive addresses.

Because there is no subtraction before the squaring, there is no cancellation problem: the sum of non-negative terms is accurate in float. The numerical details that remain are about `eps` and zeros: `eps` belongs inside the square root, a row of zeros must give zeros (not `0/0`), and a row of tiny values, where `mean(x^2)` is comparable to `eps`, must not be normalised as if `eps` were absent.

## Approach 1: One thread per row
### Intuition
Thread `r` sums the squares of its row, computes `rsqrt(ms + eps)`, then writes the row. Nothing to coordinate.

### Implementation
```include cuda/naive.cu
```

### Complexity
- The 32 threads of a warp read addresses `N` floats apart at every step: each load instruction touches 32 different cache lines. Only `M` threads exist, so a small batch under-fills the GPU.

## Approach 2: One block per row
### Intuition
A 256-thread block per row. Pass 1: each thread accumulates `x[j]^2` over a strided slice (coalesced), a shuffle tree plus an 8-entry shared array reduces to the row total and thread 0 publishes `rsqrtf(total / N + eps)` through shared memory. Pass 2 re-reads the row (L1/L2 hit) and writes `x * factor * gamma`.

### Implementation
```include cuda/solution.cu
```

### Complexity
- DRAM traffic `8 * M * N` bytes (one read, one write); `gamma` stays in cache. Two `__syncthreads()` per row.

## Approach 3: One warp per row
### Intuition
Lane `l` owns columns `l, l + 32, ...`; a butterfly `__shfl_xor_sync` leaves the total in **every** lane, so no shared memory and no barrier are needed at all. The kernel is simpler, but each warp now has 64 serial loads per lane to overlap (with N = 2048) instead of 8 per thread spread over 8 warps, and it needs more resident rows to hide latency.

### Implementation
```include cuda/alt_warp_per_row.cu
```

## Performance on your GPU
```perf-table
```
The matrix is 16384 x 2048 = 134 MB in and 134 MB out. The block-per-row kernel takes 0.432 ms (621 GB/s, ~90% of the DRAM peak). The warp-per-row kernel, with no barriers at all, is 1.3 times slower (0.566 ms): fewer independent loads per row in flight. Thread-per-row takes 1.974 ms, 4.6 times slower than the solution.

## Common mistakes
- **`eps` outside the root** (`1 / (sqrt(ms) + eps)`) or omitted: the "tiny values with eps = 1e-4" test needs `sqrt(ms + eps)` (*Wrong Answer*); omitting `eps` also turns a zero row into `NaN`.
- **Dividing by `N - 1`** (a sample estimate): off by `sqrt(N/(N-1))` (*Wrong Answer*, visible for the small `N` tests).
- **Subtracting the mean** by habit from layer norm: that is a different function (*Wrong Answer*).
- **Forgetting `gamma`** (*Wrong Answer*).
- **Reading the broadcast factor before the barrier**: thread 0 writes `factor` to shared memory and the others read it without a `__syncthreads()` in between (*Race Detected*).
- **Using `x * x` accumulated across the whole matrix** instead of per row, or computing it with one thread per row for a huge `N` (slow, *Wrong Answer* if the row is cut short).

## Going further
In a transformer block RMSNorm runs after every residual add; fused kernels perform `y = rmsnorm(x + residual)` in one pass ([Fused Residual + RMSNorm](#/arena/fused-residual-rmsnorm)), and quantised inference folds the following matmul's input quantisation in as well. Because the data of a row is read twice, the row can be kept in registers (with `N / 256` values per thread) so that the kernel is a pure one-read-one-write streaming kernel.
