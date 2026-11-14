## Overview
Log-softmax is `x_j - log(sum_k exp(x_k))` evaluated for every row. Mathematically it is the log of the softmax, but numerically the two are very different: for an entry 2000 below the row maximum the softmax underflows to exactly `0`, its log is `-inf`, while the correct log-softmax is a perfectly ordinary `-2000`. The fix is the **log-sum-exp** trick, `lse = m + log(sum exp(x - m))` with `m` the row maximum, and `out = x - lse`. As in [Softmax](#/arena/softmax), `m` and the sum can be produced in a single pass with the running pair `(m, s)` (online softmax statistics): adding `x` either adds `exp(x - m)` or, when `x` is a new maximum, rescales `s` by `exp(m_old - x)` first.

What remains is a mapping question, as in [Puzzle 14](#/puzzles/p14_row_sum): the matrix is row-major with rows of 4096 floats, there are 16384 rows, and each row needs one reduction followed by one elementwise pass.

## Approach 1: One thread per row
### Intuition
Thread `r` makes three serial passes over its row: maximum, sum of `exp(x - max)`, then the output. It is easy to write and numerically sound.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `3N` per row and two `exp` per element. At every step the 32 threads of a warp read addresses 16 KB apart (one cache line each) and write to a different line each too, and only `M` threads exist. The cache has to hold 128 rows' worth of lines at once for the second and third pass to hit.

## Approach 2: One block per row, online statistics
### Intuition
A 256-thread block owns a row. Pass 1: thread `t` scans columns `t, t + 256, ...` (consecutive threads read consecutive addresses: coalesced) maintaining its pair `(m, s)`; the pairs are merged with shuffles and an 8-entry shared array (merge rule: `m = max(m1, m2)`, `s = s1 * exp(m1 - m) + s2 * exp(m2 - m)`, skipping a side that is still `-inf`). Pass 2 re-reads the row, which is 16 KB and therefore still in L1/L2, and writes `x - lse`. DRAM sees one read and one write per element.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `8 * M * N` bytes from DRAM, `exp` count `M * N` (online pass) and `log` count `M`. Parallelism `256 * M` threads, and the block version also works for a single very long row.

## Approach 3: One warp per row
### Intuition
The same algorithm with a warp per row (8 rows per 256-thread block): no shared memory and no barriers, only shuffles. Each lane has to scan 128 columns serially, with a data-dependent branch (new maximum or not) and an `exp` per element, so each warp has much less independent work to overlap than a block of eight warps has.

### Implementation
```include cuda/alt_warp_per_row.cu
```

## Performance on your GPU
```perf-table
```
The matrix is 16384 x 4096 = 268 MB in and 268 MB out, beyond the L2. The block-per-row kernel takes 0.899 ms, 597 GB/s, about 90% of the DRAM peak. The warp-per-row kernel is 1.5 times slower at 1.339 ms: with one warp per row there is less latency hiding for the `expf` chain, even though the arithmetic is identical. The thread-per-row naive version needs 5.624 ms (6.3 times slower).

## Common mistakes
- **`log(softmax(x))`**: entries far below the maximum give `log(0) = -inf`. The `[-1000, 1000]` test produces entries near `-2000` (*Wrong Answer*).
- **No max subtraction** (`log(sum exp(x))`): `exp(1000)` is `inf`, so every output is `-inf` or `NaN` (*Wrong Answer*).
- **Forgetting to add `m` back** (`lse = log(s)` where `s` was computed relative to `m`): off by `m` in every output (*Wrong Answer*).
- **Merging `(m, s)` pairs without rescaling**: the sum is wrong whenever different lanes see different maxima (*Wrong Answer*).
- **Missing `__syncthreads()`** between writing the 8 per-warp pairs and reading them (*Race Detected*), or between two uses of the same shared array.
- **Early `return` of some lanes** before a full-mask `__shfl_down_sync` (undefined behaviour: wrong results or a hang, *Time Limit Exceeded*).

## Going further
This is the output layer of every classifier: cross-entropy loss is `-log_softmax[label]`, so fused implementations compute `lse` per row and subtract the label logit, never storing the full log-probability matrix ([Cross-Entropy](#/arena/cross-entropy)). For vocabularies of 100K+ entries one block per row is still right, but rows can be split across several blocks that exchange their `(m, s)` pairs. The backward pass needs only `softmax = exp(out)`, which is why frameworks save the log-softmax output.
