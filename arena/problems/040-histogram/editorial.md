## Overview
A histogram is a scatter with conflicts: every element increments the counter of its bin, and elements that share a bin collide. The data decides how bad that is. With uniform data and 256 bins each counter receives `N/256` updates spread over time; with skewed data (here 87% of the elements in one bin) all threads of all blocks keep hitting the same address. The solution is **privatization**: each block builds its own histogram in fast **shared memory**, where atomics are cheap and collisions are local, and merges it into the global result once at the end, as in [Puzzle 21](#/puzzles/p21_histogram).

Two correctness points: the update must be atomic (a plain `local[v]++` loses counts, and it fails the all-equal test because thousands of threads write the same word), and `hist` is uninitialized, so it must be cleared before the blocks add into it. The kernel is memory-bound: the counting itself is one shared atomic per element.

## Approach 1: One global atomic per element
### Intuition
Thread `i` does `atomicAdd(&hist[input[i]], 1)`. It is correct without any shared memory, loop or merge step.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `4 * N` bytes of input, but `N` global atomics, executed by the L2. When the data is spread over many bins the atomics hit different addresses and are processed in parallel; when most elements share a bin, the L2 serializes them on one address.

## Approach 2: Privatized shared-memory histograms
### Intuition
1. Launch a modest grid (8 blocks of 256 threads per SM = 528 blocks): every block loops over many elements.
2. The block zeroes `B` ints of dynamic shared memory (at most 4 KB) and synchronizes.
3. A grid-stride loop with `int4` loads (16 bytes in flight per thread, tail handled separately) does `atomicAdd(&local[v], 1)` in shared memory.
4. After a second `__syncthreads()` each non-zero bin is added into `hist` with **one** global `atomicAdd` per bin per block: 528 blocks x 1024 bins at most, i.e. about half a million global atomics instead of 64 million.

Shared-memory atomics on collisions inside a warp are serialized by hardware, but each costs a few cycles. Even with 87% of the elements in one bin the kernel stays at DRAM speed (below).

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `4 * N + 4 * B * blocks` bytes. Work `N` shared atomics. Shared memory `4 * B` bytes per block, so up to 8 resident blocks per SM fit easily.

## Approach 3: Warp-aggregated atomics
### Intuition
Lanes of a warp that hold the same bin can be merged before touching memory: `__match_any_sync` returns for each lane the mask of lanes with an equal value, and only the lowest lane of each group issues a single `atomicAdd(&local[v], popc(mask))`. With a hot bin this replaces 32 serialized increments by one. The catch: `__match_any_sync` costs several instructions per call, and it needs all participating lanes to be convergent, so the loop must be arranged so that the call is made by exactly the active lanes (a mistake here hangs the kernel).

### Implementation
```include cuda/alt_warp_aggregated.cu
```

## Performance on your GPU
```perf-table
```
The benchmark has two cases of 64,000,000 ints (256 MB, far beyond the L2): uniform over 256 bins, and 87% in one of 1024 bins. The privatized version takes 0.399 ms and 0.402 ms (641 GB/s and 636 GB/s, ~95% of the DRAM peak): contention inside shared memory costs nothing measurable, and the skew makes no difference. The one-global-atomic-per-element kernel takes 14.377 ms on the uniform data (36.0 times slower) and 27.634 ms on the skewed data (68.7 times slower): it is slow even with uniform data (64 million L2 atomics) and the skew roughly doubles it. The warp-aggregated version is 0.403 ms on the skewed input (no gain: shared atomics were not the bottleneck) and 0.719 ms on the uniform input (1.8 times slower): the extra match instructions are pure overhead there. So the lesson on this GPU is: privatize into shared memory first; reach for warp aggregation only after measuring that shared-memory conflicts are the bottleneck.

## Common mistakes
- **Non-atomic increments** (`local[v]++`): updates are lost whenever two threads hit the same bin simultaneously. Random data hides it partly; the all-equal test and the skewed test expose it, and racecheck reports the hazard (*Wrong Answer* or *Race Detected*).
- **Not clearing `hist`**: the output is uninitialized memory, so counts start from garbage (*Wrong Answer*).
- **A missing `__syncthreads()`** after zeroing the shared histogram (some threads count into bins that are then zeroed) or before the final merge (the merge reads incomplete counts): *Wrong Answer* or *Race Detected*.
- **Storing instead of adding the per-block counts** (`hist[b] = local[b]`): only the last block's counts survive (*Wrong Answer*).
- **An off-by-one in the loops over bins** (`b < B - 1`) or dropping the `N % 4` tail of the `int4` loop (*Wrong Answer*).
- **Forgetting the dynamic shared-memory size** in the launch (`<<<blocks, threads>>>` instead of `<<<blocks, threads, B * sizeof(int)>>>` with an `extern __shared__` array): the array has zero bytes and the kernel faults (*Runtime Error*, illegal address).
- **A subtle one that the tests cannot see:** removing the `__syncthreads()` after zeroing the shared histogram is a real race (a fast warp could count into a bin before a slow warp zeroes it), yet on this GPU it passes every test and racecheck, because zeroing 1024 words finishes long before the first global load returns. Add the barrier anyway: a bug that never fails is still a bug.

## Going further
When the bin count outgrows shared memory (tens of thousands of bins) you can histogram in passes over bin ranges, or keep per-warp sub-histograms in registers when `B` is small. The same privatize-then-merge pattern implements `scatter-add` ([Scatter Add](#/arena/scatter-add)), counting sort and radix sort digit counting ([Radix Sort](#/arena/radix-sort)), and the per-bucket counts of a sparse matrix builder. NVIDIA's CUB offers `DeviceHistogram` with several strategies including shared-memory and global atomics, chosen by the number of bins.
