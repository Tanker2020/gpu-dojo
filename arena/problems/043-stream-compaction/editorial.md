## Overview
Stream compaction keeps the elements that satisfy a predicate and packs them, **in order**, at the start of the output. It is filtering, removing padding tokens, dropping dead particles, building the list of "active" things for the next kernel. The key insight: the output position of a kept element is **the number of kept elements before it**, which is an *exclusive prefix sum of the 0/1 keep flags*. So compaction is a scan with a scatter on top. If you did [Inclusive Prefix Sum](#/arena/prefix-sum) and [Puzzle 19](#/puzzles/p19_filter), this is the same machinery with a count instead of a float sum.

What makes it a *different* problem from a plain scan is how little you want to move: the flags are not worth storing, and only the kept elements are written. The best kernel reads the input once and writes only the survivors (6 bytes per input element when half survive, 4.06 when 1 in 64 does).

A tempting shortcut is to let every kept element grab a slot with `atomicAdd(count, 1)`. It computes the right *set* and the right count, but the slots are handed out in arbitrary order, so the order guarantee is lost (*Wrong Answer*). The scan is how you get both.

## Approach 1: flags, a global scan, then scatter
### Intuition
The textbook decomposition: (1) turn every element into a flag and scan the flags (a block-level Hillis-Steele scan writing each element's position inside its block into a full-size `int` array, plus a per-block total), (2) scan the block totals with one block, (3) scatter: element `i` is written to `pos[i] + block_offset` if it is kept.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `O(N log B)` for the Hillis-Steele scan (`B` = 1024), span `O(log N)`. Traffic: kernel 1 reads 4 and writes 4 bytes per element (`pos`), kernel 3 reads the input and `pos` again (8) and writes the survivors (2 on average): about **18 bytes per element** and three launches, versus 6 for the ideal. The flag array is the waste: it exists only to be read back.

## Approach 2: reduce-then-scan, no flag array
### Intuition
Do not materialise anything per element. (1) Every block *counts* the kept elements of its tile (4 bytes read per element, nothing written but one `int` per tile). (2) One block turns the tile counts into "kept elements before this tile". (3) Every block re-reads its tile, scans the flags in shared memory/registers and writes its survivors at `tile_offset + local_rank`. The input is read twice but the intermediate array is only `N / 2048` ints.

### Implementation
```include cuda/alt_reduce_then_scan.cu
```

### Complexity
- Traffic: `8N` bytes read, `4 * kept` written, so **10 bytes per element** at 50% survivors, 8.06 at 1/64. Three launches. The second read of the input is what the next approach removes.

## Approach 3: single pass with decoupled look-back
### Intuition
Same structure as the single-pass scan of [Inclusive Prefix Sum](#/arena/prefix-sum), with integer counts. One block per tile of 2048 elements (256 threads x 8 elements, loaded as two `float4`). Each thread counts its own survivors, the block scans the 256 thread counts (warp shuffles, then one warp scans the 8 warp totals), and then the only inter-block step happens: a tile publishes its count as an AGGREGATE in a 64-bit status word (state in the high 32 bits, value in the low 32), walks back over the earlier tiles accumulating counts until it sees a tile with a final PREFIX, and publishes its own PREFIX. Tiles take their number from an atomic ticket, so a tile only ever waits for a tile that has already started and the look-back cannot deadlock. Finally each thread writes its survivors one after another starting at `tile_prefix + thread_rank`, and the last tile writes the grand total to `*count`.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic: **4N bytes read, 4 * kept written**: 6 bytes per element at 50% survivors and about 4.06 at 1/64. One launch plus a `cudaMemset` of the status words (8 bytes per tile, about 160 KB at N = 40M) (they must be zero at every call). The survivors of a thread are written to consecutive addresses, so stores are only partly coalesced, but because a tile writes one contiguous range the L2 merges them.

## Performance on your GPU
```perf-table
```
Test 1 (N = 40,000,000, about half kept) takes 0.395 ms with the look-back kernel (607 GB/s counting 6 bytes per element, essentially the DRAM peak). Reduce-then-scan takes 0.657 ms (1.7 times slower: it reads the input twice) and the flag-array version 1.615 ms (4.1 times slower, three kernels and an N-int array). Test 2 keeps 1 element in 64, so the writes nearly vanish and the single pass is a pure streaming read: 0.265 ms. The two-pass version barely improves (0.527 ms) because its second read of the input does not shrink.

## Common mistakes
- **Handing out slots with `atomicAdd(count, 1)`**: right set, right count, wrong order (*Wrong Answer*). Order needs a scan.
- **Keeping `x >= 0`** instead of `x > 0`, or treating `-0.0` as positive (*Wrong Answer* on the zeros test).
- **Forgetting the tile offset** (writing at the thread's rank inside the tile only): every tile overwrites the start of the output (*Wrong Answer*).
- **Taking the grand total from the wrong tile** or never writing `*count` (*Wrong Answer*: the `count` array is compared too). The total is the inclusive prefix of the LAST tile.
- **Not clearing the look-back status words before each call** (they are scratch that survives between calls): the second test sees leftovers (*Wrong Answer*: the count already holds the previous call's totals).
- **Unguarded loads in the last, partial tile** (using the vector path for a tile that is not full): the elements beyond `N` are counted and written (*Wrong Answer*: `count` is too large, or *Memory Error*).
- **Treating an empty status word as a zero count** instead of waiting for it (the look-back then adds nothing and walks on past tile 0): wrong prefixes or an out-of-range index (*Wrong Answer*, *Runtime Error*).
- **A missing `__syncthreads()`** before the other threads read the tile offset thread 0 just computed (*Wrong Answer*).

## Going further
This is `DeviceSelect::If` / `DevicePartition` in CUB and the `copy_if` of Thrust, and the same look-back scan implements them. Compaction is the glue of GPU pipelines: culling invisible primitives, collecting the frontier of a graph search ([Segmented Prefix Sum](#/arena/segmented-prefix-sum) shows the pair-operator trick for ragged data), and removing finished sequences from a batch. Generalisations: stable partition (write the rejected elements to the back, using the complementary count), compaction of indices instead of values, and run-length encoding (compact the positions where the value changes).
