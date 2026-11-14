## Overview
The maximum of every window of `W` consecutive values is a standard feature in time-series analysis (rolling max), a morphological dilation in image processing and the core of "max pooling with stride 1". Serially there is an elegant `O(N)` algorithm, the **monotonic deque**: keep the indices of a decreasing sequence of candidates; each element is pushed and popped once. A deque is sequential state, so a GPU needs another structure.

The key property is that **max is idempotent**: `max(a, a) = a`. Overlapping windows are therefore harmless. If `a_j[i]` is the maximum of the `2^j` values starting at `i`, then `a_{j+1}[i] = max(a_j[i], a_j[i + 2^j])`. After `⌊log2 W⌋` such "doubling" steps you hold windows of width `m` (the largest power of two ≤ W), and any window of width `W` is covered by two of them: `out[i] = max(a[i], a[i + W - m])`. That is `log W` operations per element instead of `W`.

Related earlier puzzle: [Puzzle 9](#/puzzles/p09_pooling) (pooling: a window over neighbouring elements).

## Approach 1: scan the window (one thread per output)
### Intuition
`out[i]` is the maximum of `x[i..i+W-1]`: a loop of `W` loads per thread. Neighbouring threads read overlapping windows, so the caches absorb the loads.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N·W)` work and `N·W` load instructions. For small `W` this is excellent (with `W = 16` it is the fastest kernel, running at the memory limit); it falls apart as `W` grows: 10 times slower at `W = 1000`, 18 times at `W = 4096`.

## Approach 2: doubling in global memory
### Intuition
Do the doubling steps as separate kernels between two global buffers: `log2 W` launches, then a final combine.

### Implementation
```include cuda/alt_global_doubling.cu
```

### Complexity
`O(N log W)` work but `log2 W` full passes over the array in DRAM (8 bytes per element each). It is slower than the tiled version at every `W` (2.3 ms at W = 16 where the naive kernel is at the memory limit, 4.6 ms at W = 1000, 6.0 ms at W = 4096), but its cost grows only logarithmically in `W`.

## Approach 3: doubling in shared memory tiles (the solution)
### Intuition
A block produces 1024 consecutive outputs. It loads the `1024 + W - 1` inputs it needs (the window halo, up to 5119 floats) into shared memory, runs all doubling steps there, ping-ponging between two shared buffers so that no thread overwrites a value another thread still has to read, and writes the outputs. The data touches DRAM once (plus the halo overlap, which comes from L2).

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(N log W)` shared-memory operations and one pass over DRAM. The cost per output grows with `log W` and with the halo ratio `(TILE + W - 1) / TILE`, which is why the largest windows are the slowest case: the kernel is not memory-bound for `W ≥ 1000`.

## Performance on your GPU
```perf-table
```
`N = 33,554,432`. `W = 16`: the solution takes 0.516 ms (520 GB/s, near the memory limit), the naive scan 0.442 ms, doubling in global memory 2.26 ms. `W = 1000`: 1.26 ms, 12.1 ms (9.6 times slower), 4.63 ms. `W = 4096`: 2.60 ms (103 GB/s: halo and `log2 W = 12` steps), 51.0 ms (20 times) and 5.98 ms. The reference itself has headroom at the largest windows; see Going further.

## Common mistakes
- **Combining with the wrong offset**: `out = max(a[i], a[i + m])` instead of `a[i + W - m]` is right only when `W` is a power of two. *Wrong Answer* on the first example (`W = 3`).
- **A single shared buffer** updated in place: a thread overwrites `a[i + m]` before another has read it. *Wrong Answer*, data dependent (it first showed on the `W = 64` test). Same for a missing barrier after each step.
- **Halo one element short** (`TILE + W - 2`): the last output of each tile is wrong. *Wrong Answer*, found by the `W = 3` test with 5,000 elements.
- **Unguarded loads** of the halo past the end of `x`: *Memory Error* (outputs correct); **unguarded stores** for the last tile: *Wrong Answer* (canary).
- **Grid rounded down** (`outN / TILE`): *Runtime Error* (empty grid) for the small tests.
- **Starting a running maximum at 0** (so that the first element is skipped, or negative windows are reported as 0): *Wrong Answer*, the first example (a loop `m = 0; for j = 1..W-1` drops `x[i]`), and all-negative data fails the same way.
- **Padding policy is not a bug here**: only complete windows are reported, so values past the end never reach an output; nothing needs to be padded with −∞.

## Going further
**Van Herk / Gil-Werman** computes every window maximum with only three comparisons per element, independent of `W`: split the array into blocks of `W`, compute the prefix maxima and the suffix maxima within each block (two segmented scans), and `out[i] = max(suffix[i], prefix[i + W - 1])`. It is the right algorithm for the large-window end of this benchmark and is what image-processing libraries use for rectangular dilation (the 2D case is separable: filter rows, then columns). For the pooling variant see [Max Pooling 2D](#/arena/max-pool-2d); for the sequential structure and scans see [Prefix Sum](#/arena/prefix-sum).
