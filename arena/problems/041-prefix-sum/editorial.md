## Overview
An inclusive prefix sum looks inherently sequential, but because `+` is associative it can be computed hierarchically. For 40 million elements no single block can do the job and blocks cannot synchronize, so the scan must be built from a **tile-level scan**, plus a way to give every tile the sum of everything before it. This is [Puzzle 12](#/puzzles/p12_prefix_sum) and [Puzzle 13](#/puzzles/p13_prefix_sum_blocks) at full scale. The strategies differ in how many times they move the data across DRAM:

- **Scan-then-propagate:** scan each tile, scan the tile totals, add the offsets: the data is read, written, read and written again (16 bytes per element).
- **Reduce-then-scan:** reduce each tile to its sum, scan the sums, then scan each tile again with its offset: the input is read twice, the output written once (12 bytes per element).
- **Single-pass, decoupled look-back:** every tile scans itself and then *waits for its predecessors* (not for a global barrier) to learn its offset; the input is read once and the output written once (8 bytes per element, the minimum).

The tolerance (relative to the sum of magnitudes so far) lets any tree-shaped float scan through.

## Approach 1: Hillis-Steele tiles, then propagate
### Intuition
The simplest block scan to write is Hillis-Steele: in step `d` every thread adds the value `2^d` positions to its left, so after 10 steps a 1024-element tile is scanned. It does `n log n` additions instead of `n`, and every step needs a barrier. Then scan the tile totals, then add each tile's offset to its outputs in a third kernel.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `O(N log B)` in the tiles; traffic read `N` + write `N` (local scans) + read `N` + write `N` (offsets) = `16 N` bytes, plus 10 barriers per tile.

## Approach 2: Reduce-then-scan
### Intuition
1. `tile_sums`: each block sums its 2048-element tile (coalesced, striped loads) and writes one float.
2. `scan_sums`: ONE block of 1024 threads turns the array of tile sums (about 19,500 values) into exclusive prefixes: every thread scans a contiguous chunk, the chunk totals are scanned across the block, and every thread adds its offset.
3. `tile_scan`: each thread loads 8 consecutive elements (two `float4`), scans them in registers, the thread totals are scanned with warp shuffles (`__shfl_up_sync`) plus a shared array of 8 warp totals, and the thread adds `tile prefix + its exclusive offset`. Outputs are stored as `float4`.

Traffic is `12 N` bytes: 50% more than the minimum.

### Implementation
```include cuda/alt_reduce_then_scan.cu
```

### Complexity
- Work `O(N)`, traffic `12 * N` bytes, three launches; the middle kernel runs on a single SM but handles only `N / 2048` values.

## Approach 3: Single-pass scan with decoupled look-back
### Intuition
Only one kernel. Each block takes its tile number from an `atomicAdd` ticket, so tile `t` only starts after tiles `0..t-1` have started (this is what makes it safe to wait for them: they cannot be stuck behind you). A block loads its tile, scans it exactly as above, and then needs the sum of all earlier tiles:

1. It publishes `AGGREGATE(sum of my tile)` in its **status word**: a 64-bit word holding a flag (empty / aggregate / prefix) in the high half and the float in the low half, written in one aligned store so the flag and the value become visible together.
2. It *looks back* at tile `t-1`, `t-2`, ...: an aggregate is added and the walk continues; a **prefix** (the inclusive sum of everything up to that tile) is added and the walk stops. An empty word means that predecessor is still computing: spin.
3. It publishes `PREFIX(my exclusive + my total)` so later tiles can stop at it, and finishes its outputs.

In steady state each tile sees a PREFIX word one or two steps back, so the cost of the look-back is small and the serial chain between tiles is hidden behind the memory traffic. The cost is complexity: a wrong memory order or a non-forward-progress ticket deadlocks (*Time Limit Exceeded*), and the scratch buffer (flags and the ticket counter) must be cleared before every launch.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work `O(N)`, traffic `8 * N` bytes (read once, write once) plus `8 * tiles` bytes of status words, one launch plus a tiny `cudaMemset`.

## Performance on your GPU
```perf-table
```
N = 40,000,000 floats (160 MB in, 160 MB out, far beyond the L2). The look-back scan takes 0.536 ms (597 GB/s counting the minimal 8 bytes per element: about 92% of the DRAM peak, i.e. as fast as a plain copy). Reduce-then-scan takes 0.779 ms (1.5 times slower), which matches the 12-versus-8-byte traffic ratio of 1.5. The Hillis-Steele scan-then-propagate version needs 1.466 ms (2.7 times slower): 16 bytes per element plus 10 barrier-separated steps per tile.

## Common mistakes
- **Forgetting the offsets** of earlier tiles or adding them to the wrong elements: correct for `N <= 2048` and wrong beyond (*Wrong Answer*; the 2049-element test is the first to fail).
- **Off-by-one between inclusive and exclusive**: the first element comes out 0 or the last element is dropped (*Wrong Answer*).
- **Unguarded stores in the last, partial tile**: writes past the end of `output` (*Memory Error*, or the harness's canary reports *Wrong Answer*).
- **Not clearing the look-back flags and counter** before each launch: the second call sees the first call's `PREFIX` words and returns stale offsets (*Wrong Answer* from the second test on).
- **Not waiting for a predecessor** (treating an empty status word as zero): works when tiles happen to finish in order, but returns wrong sums on a busy GPU (*Wrong Answer*, intermittent).
- **Missing `__syncthreads()`** between writing the per-warp totals and reading them: racecheck reports it (*Race Detected*).
- **Accumulating the whole scan serially in one thread in float**: for 40 million elements the rounding error of a serial float chain exceeds the tolerance (*Wrong Answer*) and the run takes seconds.

## Going further
Scans are the workhorse behind stream compaction ([Stream Compaction](#/arena/stream-compaction)), radix sort, histogram-based sorting, and sparse-matrix construction. CUB's `DeviceScan` is a decoupled look-back scan; the algorithm is due to Merrill and Garland. The [Segmented Prefix Sum](#/arena/segmented-prefix-sum) problem asks for the same skeleton over a different associative operator. If the operator is cheap and the input is 8-bit or 16-bit, the scan becomes limited by shared-memory and shuffle throughput rather than DRAM.
