## Overview
NMS is *greedy and sequential* by definition: whether box `i` survives depends on which earlier boxes survived, and a suppressed box suppresses nothing. The expensive part, though, is the **pairwise IoU tests** (`N²/2` of them for up to 32,768 boxes), and those are independent. So the standard GPU design (used by Detectron's and torchvision's CUDA kernels) is: compute all pairwise "does `a` suppress `b`" results in parallel into a **bit matrix**, then do the sequential decisions with cheap bit operations on 64 boxes at a time.

There are two more things to handle. The visiting order needs a sort by score; since no sort is available, the position of each box can be computed directly as the number of boxes that come before it (a higher score, or an equal score and a lower index). And the rule is stated to be exact (integer coordinates, `inter > thr · union` without a division) so that rounding cannot change which boxes are kept and the output can be compared exactly. Compaction of the kept boxes in visiting order is the same job as [Stream Compaction](#/arena/stream-compaction).

## Approach 1: a single block walks the boxes, testing against the kept list
### Intuition
Rank the boxes, then run the greedy loop literally. One block of 1024 threads handles the boxes one after another in visiting order; for each box, the threads test it against slices of the list of boxes kept so far, and a block-wide OR (`__syncthreads_or`) decides. If nobody suppresses it, it is appended to the list.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N · kept)` IoU tests in total, parallel only over the kept list and only on one SM. Every one of the `N` steps costs two block barriers (a few microseconds even when the list is short), so `N = 30,000` takes about 70 ms here: the barrier count, not the arithmetic, is the problem. The rank kernel (a thread per box scanning all scores) is `O(N²)` reads of a broadcast value and takes under a millisecond.

## Approach 2: bit matrix, then a tiled scan (the solution)
### Intuition
1. **Rank** (position in visiting order): each thread counts the boxes that precede its box, scanning the scores in shared-memory tiles. `order[rank] = index`.
2. **Gather** the boxes into visiting order.
3. **Mask kernel**: one 64-thread block per (64 boxes, 64 later boxes) tile; thread `t` tests its box against the 64 later boxes held in shared memory and builds a 64-bit word, bit `q` set when it suppresses box `64c + q`. Only the upper triangle (`c ≥ r`) and only *later* boxes are tested. Total memory `N · ceil(N/64) · 8` bytes (112 MB for 30,000 boxes).
4. **Scan**, in one block: keep a bitmask `removed` of boxes already suppressed. Process the boxes in tiles of 64. By the time we reach tile `t`, its `removed` word is complete (every earlier kept box has OR-ed its mask row into it). One thread resolves the 64 boxes of the tile in registers: box `q` is kept iff its bit in `removed` is clear, and then its own mask word for tile `t` is OR-ed in, which suppresses later boxes *in the same tile*. Then all 1024 threads OR the mask rows of the tile's kept boxes into the `removed` words of all later tiles (each thread owns some words and a quarter of the kept rows; the partial results are merged with a shared-memory `atomicOr`). The mask rows are loaded in batches of independent loads so their latencies overlap, and the diagonal words of the next tile are fetched one iteration ahead.
5. Finally the kept bits give each tile's output offset (a prefix sum over `ceil(N/64)` counts) and the indices are written in visiting order, followed by the `-1` padding.

### Implementation
```include cuda/solution.cu
```

### Complexity
Work `O(N²)` for ranks and for the mask, parallel over all SMs; the scan is `O(kept · N/64)` word loads but sequential in the tile index: `ceil(N/64)` iterations (469 for `N = 30,000`) of a few microseconds each, on a single SM. For `N = 30,000` the stages took 0.67 ms (rank), 0.84 ms (gather and mask) and 2.3 ms (scan) in a stand-alone timing with 18,688 survivors. Making the scan faster (a first version with one load at a time took 3.5 ms; batching the loads and spreading the kept rows over four thread groups brought it down to 2.3 ms) is what moves the total; the part that parallelizes well is already a small fraction.

## Performance on your GPU
```perf-table
```
Measured on this RTX 4070 Ti SUPER: 0.90 ms for 10,000 chain boxes (5,000 survivors), 2.35 ms for 20,000 clustered boxes and 4.94 ms for 30,000 small boxes with tied scores. The one-block greedy takes 5.7, 8.5 and 70 ms (6.8, 3.8 and 14.6 times slower). The working sets are small (a few MB of boxes, up to 112 MB of mask), so this is not a DRAM-bandwidth problem; it is a latency problem on the sequential part.

## Common mistakes
- **`>=` instead of `>`** (an IoU exactly equal to `thr` suppresses): Wrong Answer on Example 1 (0 of 27 pass). The chain tests also hit the boundary on purpose (IoU 1/2 between neighbours with `thr = 1/2`: nothing is suppressed).
- **Letting a suppressed box suppress**: in the scan, OR-ing a box's mask into `removed` even though the box itself was already removed: Wrong Answer on Example 2, the chain (1 of 27 pass). This is *the* NMS bug.
- **Ties**: ranking ties by higher index first, or not breaking them at all (two boxes get the same rank and one overwrites the other in `order`): Wrong Answer on Example 2 (1 of 27 pass).
- **IoU details**: `+1` in the widths (the "pixel" convention) gives Wrong Answer on Example 1; an area that uses the wrong coordinates likewise; treating a zero union as "suppresses" (e.g. `|| union <= 0`) fails Example 2, where two identical zero-width boxes must both survive.
- **Forgetting to update the last tile's `removed` word** (a loop bound off by one in the scan): Wrong Answer on the first test with more than one word (7 of 27 pass); boxes in the final partial word are never suppressed.
- **Output**: not writing the `-1` padding, or not writing `count`: Wrong Answer on Example 1 (the uninitialized output buffer is filled with a pattern, not zeros).
- **A missing barrier** between the diagonal word being written to shared memory and thread 0 reading it, or between the resolve step and the OR step: `racecheck` reports the first (Race Detected, with all 27 outputs right), the second gave Wrong Answer in my runs (7 of 27 pass). As always the verdict of a race can depend on timing.
- **Not bugs, although they look like it**: using the division form `inter / union > thr` is Accepted (the quotients of these integers never round to the wrong side of `thr`, and `0/0` is NaN, which compares false); setting the bit of the box itself in its own mask row is harmless (the box was already decided); and not clamping the loop over the 64 boxes of a partial last word reads zero-filled boxes that cannot suppress anything.

## Going further
- **Faster scan**: the dependency chain over tiles is what limits this solution. Production kernels (torchvision) run the scan on the CPU, or process each tile of boxes in a different warp with a pipelined hand-off; also, boxes of different classes are independent, so batched NMS (many images, many classes) fills the GPU by running one scan per (image, class) in parallel.
- **Sorting**: with many millions of boxes the `O(N²)` rank should become a real sort ([Radix Sort](#/arena/radix-sort)), and the mask would be restricted to nearby boxes by a spatial grid or a sweep, since most pairs do not overlap at all.
- **Variants**: Soft-NMS decays scores instead of removing boxes; Matrix NMS computes the decay for all boxes in one pass from the IoU matrix and needs no sequential scan at all.
- **Related problems**: [Nearest Neighbor](#/arena/nearest-neighbor) is another all-pairs computation with a tie rule, and [Connected Components](#/arena/connected-components) is the other problem where a result depends on a chain of earlier decisions.
