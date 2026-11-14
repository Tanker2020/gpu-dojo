## Overview
Gather has no arithmetic and no reuse: `out[i] = src[idx[i]]`. The index and output accesses are perfectly coalesced, but the `src` access is data-dependent: for random indices each lane of a warp reads a different cache line. The lesson is the cost of random access, not a clever kernel ([Puzzle 6](#/puzzles/p06_blocks) for the mapping).

## Approach 1: One thread per output
### Intuition
Thread `i` reads `idx[i]`, then `src[idx[i]]`, then writes `out[i]`. The compiler can issue the independent loads of many threads at once, which is what hides the DRAM latency; there is nothing else to tune at Easy level.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Nominal traffic `12 * N` bytes (index, value, output). Real traffic is larger: each random 4-byte read of `src` fetches a 32-byte sector, so up to 8x amplification on `src`, and with `M` = 25M the 100 MB source also exceeds the L2, so almost every read misses.

## Performance on your GPU
```perf-table
```
M = N = 25,000,000 with uniformly random indices. Measured: 3.657 ms, which is an *effective* 82 GB/s on the nominal 12 bytes per element, about an eighth of the sequential rate. Roughly 100 MB is read from `src` as 32-byte sectors (800 MB of sector traffic) plus 200 MB of streaming. With `perf` off there is nothing to compare against: every simple kernel is limited by the same sectors.

## Common mistakes
- **No guard** (`i < N`): out-of-bounds read of `idx` and write of `out`. *Wrong Answer* or *Memory Error*.
- **Using `M` as the loop bound** instead of `N` (the two sizes differ): *Wrong Answer* or out-of-bounds access.
- **Treating `idx` as sorted or unique**: the tests use heavy duplication and the extremes `0` and `M - 1`.
- **Reading `src[i]`** instead of `src[idx[i]]`: caught by the first example.
- **`size_t` vs `int`**: fine for these sizes; just keep `i` in `int` and avoid `blockDim`-size overflow.

## Going further
Gather is the read half of scatter/gather. The write half (Scatter-Add) needs atomics when indices collide. Real systems reduce the cost of random reads by sorting the indices first (improving locality), by using texture/read-only caches, or by restructuring data (e.g. keeping embedding rows together so one lookup is one wide coalesced read). See Embedding Lookup.
