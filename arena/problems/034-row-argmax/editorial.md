## Overview
This is [Argmax](#/arena/argmax) done `M` times: one independent `(value, index)` reduction per row, with the same combine rule (larger value wins, equal values keep the **smaller** column). The matrix is row-major, so a row is contiguous in memory, and the problem reduces to one question: **how many threads should cooperate on a row, and which ones?** The answer decides whether the loads coalesce. It is the pattern of [Puzzle 14](#/puzzles/p14_row_sum) with a different combine operator.

## Approach 1: One thread per row
### Intuition
Thread `r` scans its row from left to right keeping the best index. No communication at all, trivially correct.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `4 * M * N` bytes in the ideal case. But at every step the 32 threads of a warp read addresses `N` floats (16 KB here) apart, so each load instruction touches 32 different cache lines and uses 4 bytes of each; the other bytes are fetched again on the next iterations if they survived in the cache. With only `M` threads the GPU is also under-filled for small `M`.

## Approach 2: One warp per row
### Intuition
Lane `l` of a warp scans columns `l, l + 32, l + 64, ...` of its row: each iteration the warp reads 128 consecutive bytes, one perfectly coalesced cache line. Inside a lane indices only grow, so a strict `>` keeps the lane's first tie; the 32 lane results are combined with `__shfl_down_sync` using the full rule (larger value, or equal value with the smaller index). Lane 0 writes `output[row]`. The row guard `if (row >= M) return;` is evaluated by whole warps, so the full-mask shuffles stay legal.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `4 * M * N + 4 * M` bytes, all coalesced; `32 * M` threads are launched. The warp reduction costs 5 rounds of 2 shuffles per row, negligible against 4096 columns.

## Approach 3: One block per row
### Intuition
Give the row to a whole 256-thread block: each thread scans `N / 256` columns, then shuffles and a small shared array combine the pairs. For the benchmark shape it is exactly as fast as the warp version (both saturate the memory); it wins when there are *few, very long rows*: with `M = 1` and `N = 10,000,000` the warp-per-row kernel would run on a single warp, the block version on 8, and a block-per-row-plus-second-stage scheme (as in Argmax) on the whole GPU.

### Implementation
```include cuda/alt_block_per_row.cu
```

## Performance on your GPU
```perf-table
```
The matrix is 16384 x 4096 floats = 268 MB, far beyond the 48 MB L2. The warp-per-row and block-per-row kernels both run in about 0.421 ms (638 GB/s, ~95% of the DRAM peak). The thread-per-row version needs 0.977 ms (275 GB/s), 2.3 times slower: the strided access wastes most of every cache line on first touch. It is not catastrophic here because each thread eventually consumes the whole 128-byte line it pulled in (the lines survive in L1/L2 between iterations); its cost is the extra traffic through the cache hierarchy and the low parallelism.

## Common mistakes
- **Wrong tie-break** (`>=` in the lane scan, or no index comparison in the shuffle combine): returns a maximum but not the first one; the tests with 4 distinct values per row and with all-equal rows fail (*Wrong Answer*).
- **Initialising the running maximum with 0**: rows with only negative values return the placeholder index (*Wrong Answer*).
- **Row stride `M` instead of `N`**: wrong on every non-square matrix (*Wrong Answer*).
- **No `row >= M` guard** when the number of warps launched exceeds `M`: out-of-bounds reads and writes (*Memory Error* or *Wrong Answer* from the write guard canary).
- **Exiting individual lanes before the shuffle** (e.g. `if (j >= N) return;` per lane): a full-mask `__shfl_down_sync` with exited lanes is undefined and can hang (*Time Limit Exceeded*).
- **Missing `__syncthreads()`** in the block-per-row version between writing and reading the per-warp pairs (*Race Detected*).

## Going further
Row-wise argmax is the "greedy decode" step of a language model (argmax over the vocabulary of every sequence in the batch), and top-k sampling extends it to [Top-K Selection](#/arena/top-k). For very wide rows (a vocabulary of 128K entries) a block per row, or several blocks per row followed by a combine, is the standard choice; for short rows (N below ~64) pack several rows into one warp. Compare with [Row-wise Log-Softmax](#/arena/log-softmax-rows), which has the same traffic pattern but a different reduction.
