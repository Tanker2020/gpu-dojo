## Overview
Sparse matrix-vector multiplication reads each nonzero exactly once and does one multiply-add with it, so it is the most memory-bound kernel there is. What makes it interesting on a GPU is the *irregularity*: rows have very different lengths, and the entries of `x` are gathered from arbitrary columns. The mapping from rows to threads decides everything. The warp-per-row pattern builds on [Puzzle 17](#/puzzles/p17_warp_sum) and the row reduction of [Puzzle 14](#/puzzles/p14_row_sum).

## Approach 1: One thread per row ("CSR-scalar")
### Intuition
Thread `r` loops over the nonzeros `row_ptr[r] .. row_ptr[r+1]-1` and accumulates `values[j] * x[col_idx[j]]`. It is the obvious translation of the sequential code and it is correct, including for empty rows.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `2 * nnz` FLOPs; traffic about `12 * nnz + 8 * M` bytes (4-byte value, 4-byte column index and a 4-byte gather of `x` per nonzero, plus `row_ptr` and `y`).
- *Load imbalance:* a warp finishes when its slowest thread does. Most rows here have fewer than 12 entries, but a few have 50,000, and the thread that owns one works alone for tens of thousands of dependent iterations while the other 31 lanes idle.
- *Poor coalescing:* the 32 lanes of a warp read 32 different rows, so each load instruction touches many separate memory segments.

## Approach 2: One warp per row ("CSR-vector")
### Intuition
Give each row to a whole warp. Lane `l` handles nonzeros `row_ptr[r] + l`, `+ 32 + l`, ... so the warp reads 32 consecutive entries of `values` and `col_idx` per iteration (fully coalesced). A 50,000-entry row takes ~1,600 iterations spread over 32 lanes instead of 50,000 iterations in one. The lane sums are combined with `__shfl_down_sync` and lane 0 writes `y[r]`. `x` is read through the read-only cache (`__ldg`).

The warps exit together when `row >= M` (no lane exits early), so the full-mask shuffles are safe.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same work and traffic as before, but now the memory accesses for a row are contiguous and the load is balanced.
- Short rows (fewer than 32 nonzeros) leave lanes idle; the kernel is still limited by memory latency and the irregular gather of `x`, not by arithmetic.

## Performance on your GPU
```perf-table
```
The benchmark matrix has 2,000,000 rows and about 13.3 million nonzeros (longest row: about 50,000). By the byte formula above it moves ~180 MB. The warp-per-row kernel takes about 0.66 ms (~270 GB/s by that count) and the thread-per-row kernel 2.77 ms (65 GB/s), a 4.2x difference. Neither reaches the DRAM peak: with an average of 5.5 nonzeros per row, a 32-lane warp is mostly idle and the gather from `x` is irregular. Dedicated formats and kernels (ELL/SELL-C-sigma, merge-based SpMV, adaptive vector width) close this gap.

## Common mistakes
- **Not writing empty rows**: rows with `row_ptr[r] == row_ptr[r+1]` must give `y[r] = 0`; skipping the store leaves garbage (*Wrong Answer*, caught by the empty-row tests).
- **Missing the `row < M` guard**: the extra threads of the last block read `row_ptr` past its end (outputs may still be right, but memcheck reports it: *Memory Error*).
- **Letting some lanes skip the shuffle** (`if (row >= M) continue;` inside a loop, or returning only some lanes of a warp): the full-mask `__shfl_down_sync` then involves exited lanes (undefined behaviour).
- **Using `int` for `row * 32`** with millions of rows: `M * 32` overflows 32 bits beyond 67 million rows; compute the block count in 64 bits.
- **Assuming `nnz > 0`**: an empty matrix must still produce an all-zero `y` and not launch a zero-sized grid.
- **Float accumulation order**: results differ in the last bits between mappings, which is why the checker uses a tolerance.

## Going further
cuSPARSE and libraries such as Ginkgo and CSR5 choose between scalar, vector, and merge-path kernels depending on the matrix's row-length distribution. SpMV is the inner loop of iterative solvers (conjugate gradient), PageRank and graph neural networks; the same CSR layout drives breadth-first search. See also matrix-vector, gather and BFS.
