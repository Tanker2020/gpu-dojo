## Overview
Counting is a reduction: every element contributes 0 or 1 and the total must reach one memory location. The correct but naive solution has every matching thread do an `atomicAdd` on the same address; the efficient one first combines results inside the warp (`ballot` + `popc`, or shuffles) so that only one atomic per warp reaches the L2 ([Puzzle 18](#/puzzles/p18_reduce_sum)). The output is not zeroed for you.

## Approach 1: Atomic per match
### Intuition
Each thread tests its element and, on a match, calls `atomicAdd(count, 1)`. With 10% matches that is 5 million atomics on one address; the L2 executes them one after another.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `4 * N` bytes. Atomics: one per match, all on one address, serialized in the L2 atomic unit.

## Approach 2: Warp-level combine
### Intuition
A grid-stride loop lets each thread count matches in a register, then a shuffle reduction sums the 32 lanes and lane 0 issues one `atomicAdd` per warp. With a grid of about 1000 blocks the number of atomics is a few tens of thousands at most.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `4 * N` bytes; atomics reduced from `N / 10` to roughly `grid size * 8`. `cudaMemset` of the single counter costs one tiny launch.

## Performance on your GPU
```perf-table
```
N = 50,000,000 ints (200 MB). Measured: 0.316 ms (633 GB/s) for the warp-combined kernel and 0.772 ms for the atomic-per-match kernel, 2.4x slower. (The compiler already aggregates atomics within a warp for `atomicAdd(ptr, 1)`, which is why the gap is not larger; at higher match density it widens.)

## Common mistakes
- **Not zeroing `count`**: the buffer starts with garbage. *Wrong Answer*.
- **A `float` counter**: exact only up to 2^24 = 16,777,216. The 20-million-element all-equal test catches it. *Wrong Answer*.
- **A plain `count[0] += 1`** (non-atomic read-modify-write): lost updates. *Wrong Answer*.
- **Using `==` on floats-as-ints incorrectly or comparing `data[i]` to the index `i`**: *Wrong Answer*.
- **Shuffle with an incomplete mask** in the last warp: undefined behaviour. Use the full mask and let out-of-range lanes contribute 0.

## Going further
Counting with a predicate is the template for histogram-like and compaction kernels: compute a per-element flag, combine it hierarchically (warp, block, grid). CUB's `DeviceReduce` and `DeviceSelect` do exactly this, and stream compaction (Problem 43) turns the same flags into an exclusive scan to compute output positions.
