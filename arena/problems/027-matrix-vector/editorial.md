## Overview
GEMV reads each matrix element once and does one multiply-add with it: the arithmetic intensity is 0.5 FLOP per byte, so the kernel is bound by streaming `A` from DRAM. The question is only *how the threads are laid over the rows*. This is the row-sum pattern of [Puzzle 14](#/puzzles/p14_row_sum) combined with the dot product of [Puzzle 15](#/puzzles/p15_matmul_naive).

## Approach 1: One thread per row
### Intuition
Thread `i` loops over the row. The code is trivial, but at any moment the 32 lanes of a warp read `A[(r+t)*N + j]`: addresses `N` floats apart, 32 different cache lines, each used for 4 bytes now and the rest on later iterations (if still in L1). With 16384 rows only 16384 threads exist, which also under-fills the GPU.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `4 * M * N` bytes in the ideal case; in practice cache thrashing and the low thread count prevent reaching DRAM bandwidth.

## Approach 2: One warp per row
### Intuition
Lane `l` of a warp sums elements `l, l+32, l+64, ...` of its row: each iteration the warp reads one contiguous 128-byte line. The 32 partial sums are combined with `__shfl_down_sync` and lane 0 stores `y[row]`. `x` is re-read by every warp but stays in L1/L2.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `4 * M * N + 4N + 4M` bytes, all coalesced. Parallelism: `32 * M` threads. The warp reduction costs 5 shuffles per row, negligible against a 4096-element row.

## Performance on your GPU
```perf-table
```
16384 x 4096 (268 MB of matrix, far beyond the L2). Measured: 0.417 ms (644 GB/s, about 96% of the peak) for the warp-per-row kernel against 0.826 ms (325 GB/s) for thread-per-row, 2.0x slower.

## Common mistakes
- **Thread per row without noticing the stride**: correct, slow (*bronze* here).
- **Exiting some lanes of a warp before the shuffle** (e.g. `if (j >= N) return;` per lane): the full-mask `__shfl_down_sync` then hangs or is undefined. Guard by whole warps (`if (row >= M) return;`) and loop with `j += 32`.
- **Reading `x[j]` beyond `N`** for the last partial iteration: *Memory Error*.
- **Wrong row stride** (`row * M`): *Wrong Answer* on non-square matrices.
- **Summing in `float` with a single accumulator** over 100K elements is accepted here (tolerance 1e-3 + 1e-4 relative), but the error grows with `N`; per-lane partial sums are more accurate.

## Going further
GEMV is the decode-phase workhorse of LLM inference (batch size 1), and it is purely bandwidth-bound: that is why quantizing weights to int8/int4 speeds decoding. For wide-short matrices (few rows, huge `N`) one warp per row under-fills the GPU; use a block per row, or split `N` across blocks with an atomic or two-pass reduction.
