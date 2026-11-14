## Overview
Merging two sorted lists is trivial serially: compare the two heads, emit the smaller, advance. The loop is sequential, since which element comes next depends on all previous decisions. The way out is the **merge path** (also called co-ranking): picture the `n x m` grid whose cell `(i, j)` holds the comparison `A[i] <= B[j]`. The merge is a monotone path from the top-left to the bottom-right corner, and the point where it crosses the anti-diagonal `i + j = k` tells how many of the first `k` outputs came from `A` (`i`) and from `B` (`k - i`). That crossing point can be found independently for every `k` with a **binary search along the diagonal** (the comparison results along a diagonal are monotone: a run of "A is not larger" followed by "A is larger").

So every thread, or every block, can be given its own slice of the output and the two input slices it must merge, without looking at any other piece. The work is balanced exactly (equal-size output tiles) whatever the data are: all of `A` before `B`, interleaved, or all equal values.

Useful ideas from earlier puzzles: tiling and staging in shared memory ([Puzzle 8](#/puzzles/p08_shared_reverse)), and the scan-style two-phase structure (a cheap partition pass that produces offsets, then the real work, as in [Puzzle 13](#/puzzles/p13_prefix_sum_blocks)).

## Approach 1: every element finds its own position by binary search (rank merge)
### Intuition
The final position of `A[i]` is `i` plus the number of `B` elements that precede it. A binary search in `B` gives that count; likewise for `B[j]` in `A`. Use strict comparison on one side and non-strict on the other, so that equal elements of `A` and `B` land in different slots.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O((n + m) log(n + m))` work, `log` dependent global loads per element (random access, partly served by the caches), and scattered stores. Simple and correct, but not work-efficient: the merge itself only needs `n + m` comparisons.

## Approach 2: merge path with one binary search per thread
### Intuition
Give each thread 8 consecutive output positions. One binary search on the diagonal `d` finds where its slice starts in `A` and `B`; then it merges 8 elements serially.

### Implementation
```include cuda/alt_corank_per_thread.cu
```

### Complexity
`O(n + m)` work plus one `log` search per 8 outputs. The reads are served directly by the caches and the stores are strided (every thread writes 8 consecutive floats, 32 bytes apart from its neighbours): it is about 2.1 times slower than the tiled version.

## Approach 3: merge path by tiles, staged in shared memory
### Intuition
Two levels. First a small kernel binary-searches the diagonals at the tile boundaries (every 2048 outputs) in global memory: now each block knows its slices of `A` and `B` (together exactly 2048 elements). The merge kernel loads them with coalesced reads into shared memory; each thread searches its own diagonal inside the slices (cheap, shared memory), merges 8 elements into a staging array, and the block writes the tile out with coalesced stores.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(n + m)` work, one global binary search per tile, and `8` bytes per output of global traffic, all of it coalesced. The only structure that depends on the data is the length of the slices, which never exceeds the tile.

## Performance on your GPU
```perf-table
```
n = m = 16M: the tiled merge path takes 0.505 ms (507 GB/s, close to the DRAM limit), the per-thread variant 1.052 ms and the rank merge 1.456 ms (2.9 times slower). n = 1M, m = 31M: 0.466 ms, 0.967 ms and 1.236 ms (2.7 times). Because the partition is by output position, the unbalanced case costs the same as the balanced one.

## Common mistakes
- **Ties are not a bug here, but they would be elsewhere**: equal floats are interchangeable, so a partition that sends ties to `B` while the merge takes `A` first still produces the right list (I tried it: Accepted). With key-value pairs the same mismatch breaks stability, so keep one rule everywhere (`A` first, `<=`).
- **Search range not clamped**: the diagonal search must use `lo = max(0, d - nb)` and `hi = min(d, na)`. Without the lower bound, the search reads `B[-1]`; without the upper bound it reads past the end of `A`. *Wrong Answer* on the very first example.
- **No exhaustion checks in the merge loop**: when `A` is used up (or `B`), the comparison must not read the next element; take from the other array instead. All of `A` before `B` and the reverse are tested. *Wrong Answer*.
- **Writing the full tile** for the last, partial tile: writes past `out`. Caught by the harness canary: *Wrong Answer*.
- **A wrong offset for the `B` slice** in shared memory (using `a0` instead of `b0`): *Wrong Answer*.
- **Missing `__syncthreads()`** after loading the slices or before storing the staged tile: *Wrong Answer* (racy, data-dependent).
- **Empty arrays**: `n = 0` and `m = 0` are tested; code that dereferences `A[0]` before looking at `n` fails them.
- **A launch with too few threads**, such as `(n + m) / 8` instead of the rounded-up count: the last elements are never written (here the grid is empty for small inputs: *Runtime Error*).

## Going further
Merge path is how GPU libraries (moderngpu, CUB's merge, Thrust) implement merge, and it extends to set operations (union, intersection, difference of sorted sets), sorted joins and key-value merges. Merge sort on a GPU sorts tiles in registers and shared memory first and then merges with this machinery. Compare with radix sort (no comparisons, digit passes) and with [Top-K](#/arena/top-k), which can use a merge of per-block sorted candidates. Related: [Prefix Sum](#/arena/prefix-sum), [Stream Compaction](#/arena/stream-compaction).
