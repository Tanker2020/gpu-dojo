## Overview
`h[t] = a[t]·h[t-1] + b[t]` looks like the poster child of a sequential computation: each value depends on the previous one. The trick is to stop thinking about numbers and think about **functions**. Step `t` applies the affine map `f_t(h) = a_t·h + b_t`, and `h[t]` is `f_t(f_{t-1}(... f_0(0)))`. Composing two affine maps gives an affine map again: applying `(A1, B1)` and then `(A2, B2)` yields `(A2·A1, A2·B1 + B2)`. That operation is **associative** (but not commutative), which is all a parallel prefix scan needs. So the recurrence is a prefix sum whose "numbers" are pairs `(A, B)` and whose "plus" is the composition above; `h[t]` is the `B` component of the prefix (the map applied to `h = 0`). This is the core of modern linear RNNs and state-space models (Mamba, S4, RWKV).

You need the structure of the prefix sum from [Puzzle 12](#/puzzles/p12_prefix_sum) and [Puzzle 13](#/puzzles/p13_prefix_sum_blocks) (scan inside a block, then combine the blocks), and the same optimizations as in [Prefix Sum](#/arena/prefix-sum): the cost is the DRAM traffic. Here the minimum is 12 bytes per element (read `a`, `b`, write `h`).

**A tempting but wrong shortcut.** With `P_t = a_0 ··· a_t` one can write `h_t = P_t · Σ_{s ≤ t} b_s / P_s`, two ordinary prefix sums. It is exact on paper and useless in float: for `|a| < 1` the product `P_t` underflows to zero within a few thousand steps (division by zero, `inf`, `nan`), for `|a| > 1` it overflows. The tests contain `a = 0` (the first example already contains it) and 100,000 steps with `a` in [0.5, 0.9].

## Approach 1: scan-then-propagate with a Hillis-Steele scan
### Intuition
Scan 1024-element blocks in shared memory with the simple log-step Hillis-Steele algorithm (every step touches every element), write the block-local results and totals, scan the totals in one block, then add the carry to every element in a third kernel. Because the carry enters as `h = A_local·carry + h_local`, the local `A` prefix of every element has to be stored too.

### Implementation
```include cuda/naive.cu
```

### Complexity
Hillis-Steele does `O(n log n)` work, but the main cost is traffic: read `a`, `b` (8 bytes), write `h` and the local `A` (8), read both again (8), write `h` (4): 28 bytes per element, 2.3 times the minimum. Three launches and a one-block middle kernel.

## Approach 2: reduce-then-scan
### Intuition
First kernel: each 2048-element tile computes only its aggregate map `(A, B)`. A single block scans the aggregates (so tile `k` learns the value of `h` at the end of tile `k-1`). The last kernel re-reads `a` and `b`, scans its tile locally with warp shuffles and starts from that carry. Nothing waits for another block.

### Implementation
```include cuda/alt_reduce_then_scan.cu
```

### Complexity
`a` and `b` are read twice, `h` written once: 20 bytes per element (1.7 times the minimum), plus the tiny scan of the aggregates.

## Approach 3: single pass with decoupled look-back (the solution)
### Intuition
Every tile takes a ticket from an atomic counter (tiles then start in ticket order, so a tile can never wait for one that has not started). It scans its 2048 elements (8 per thread serially, then warp shuffles, then a shared-memory scan of the 8 warp totals), publishes its **aggregate** map, and then looks back: it reads the status of the tile before it; if that tile has published its **inclusive** map (everything from the start) the carry is known, otherwise the tile folds in its aggregate and moves one tile further back. Once the carry is known the tile publishes its own inclusive map and finishes its outputs. Aggregates and inclusive maps live in separate slots, and a flag (0, 1 or 2) published after a `__threadfence()` tells a reader which slot is valid. The input is read once and the output written once, 12 bytes per element.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(N)` work (each element takes a few multiply-adds in the thread-local run plus `log 32` shuffle steps), 12 bytes per element, one launch. The look-back adds only a few reads of per-tile status words, mostly satisfied from the L2 cache.

## Performance on your GPU
```perf-table
```
`N = 32,000,000`: the look-back solution takes 0.84 ms (458 GB/s counted at 12 bytes per element, 68% of the DRAM peak: the shuffles of two floats per scan step and the look-back serialization keep it below the 620 GB/s of a plain copy); reduce-then-scan 1.15 ms (1.4 times slower); the Hillis-Steele three-kernel version 3.85 ms (4.6 times). `N = 48,000,001`: 1.27 ms, 1.67 ms and 5.83 ms.

## Common mistakes
- **Composing in the wrong order.** `then(first, second) = (second.A·first.A, second.A·first.B + second.B)` is not symmetric. Swapping the arguments in the thread-local scan gives `h[1] = 11` instead of 5 on the second example; swapping them in the warp scan fails on the first test with more than one warp. *Wrong Answer*.
- **Forgetting the identity at the start** of each lane or warp (`in_warp` for lane 0 must be the identity map `(1, 0)`, not whatever a shuffle returns): *Wrong Answer* on the first example.
- **Treating `h[-1]` as non-zero**, or dropping the carry-in of the tile: *Wrong Answer* at the first element of the second tile (`N = 2049` exists for this).
- **Closed form with a division by the running product** (see the Overview): `0 · inf = nan` on example 2. *Wrong Answer*.
- **Missing `__syncthreads()` between publishing the carry and using it** (`s_h0`): other threads read a stale carry; *Wrong Answer* from the 5,000-element test.
- **A look-back that only reads aggregates**: tile 0 never publishes an aggregate (it has no predecessor, so it publishes its inclusive map directly); a loop that insists on the aggregate slot reads zeros for it. *Wrong Answer* at the first element of the second tile. Flags and data must also be published in order (data, `__threadfence()`, flag) and read in the opposite order; a missing fence is a timing-dependent race that this test-suite may not catch every time.
- **Using `blockIdx.x` as the tile number instead of a ticket** is formally a deadlock hazard (a block can spin on a predecessor that has not been scheduled). In practice blocks are dispatched in index order and the kernel works: the variant was *Accepted* here. It is undefined by the programming model, so do not rely on it.
- **Instability, not a bug**: for `a > 1` the true `h` grows exponentially and the float result differs from the double reference by the accumulated relative error of the products (relative error up to about `1e-3` after 70,000 steps with `a = 1.0001`, which is why such a test was dropped). The tests therefore use `|a| ≤ 1`.

## Going further
Mamba's selective scan, RWKV, GLA and S5 are exactly this scan with vector-valued state and diagonal `a`; implementations process the sequence in chunks (like the tiles here) and carry the state between chunks. The `a_t` are often kept in log space (`log a_t < 0`) so that cumulative products become sums and never underflow. Related: [Prefix Sum](#/arena/prefix-sum), [Segmented Prefix Sum](#/arena/segmented-prefix-sum) (a scan with a different associative operator).
