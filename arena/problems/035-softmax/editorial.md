## Overview
Softmax needs two global facts about the vector before any output can be written: the maximum `M` (so that `exp(x - M)` never overflows) and the sum `S = sum exp(x - M)`. Both are reductions, so on a vector of 20 million elements the kernel has three phases: a multi-block reduction for the statistics, a tiny combine, and an elementwise pass that writes `exp(x - M) / S`. It is the full-size, multi-block version of [Puzzle 22](#/puzzles/p22_softmax), built from the reduction skeleton of [Puzzle 18](#/puzzles/p18_reduce_sum).

The central idea is **online softmax**: maintain a pair `(m, s)` where `s = sum of exp(x_i - m)` over the elements seen so far. Adding an element `x` costs one `exp`: if `x <= m` then `s += exp(x - m)`, otherwise the old sum is rescaled, `s = s * exp(m - x) + 1`, and `m = x`. Two pairs combine with `m = max(m1, m2)`, `s = s1 * exp(m1 - m) + s2 * exp(m2 - m)`. Because the pair merge is associative, the maximum and the sum come out of **one pass** over the input instead of two. (The same trick, applied to attention, is the heart of FlashAttention.)

## Approach 1: One block, three passes
### Intuition
Do exactly what the textbook says inside a single 1024-thread block: pass 1 finds the maximum, pass 2 sums `exp(x - max)`, pass 3 writes the normalised values. It is numerically correct and needs no multi-block machinery.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work: `N` exps twice, traffic `3 * 4 * N` read plus `4 * N` written = 16 bytes per element.
- The single block runs on one SM out of 66 and streams all the data through it, so it uses a small fraction of the available bandwidth, whatever `N` is.

## Approach 2: Online statistics, three kernels
### Intuition
1. `softmax_stats`: about 1024 blocks, grid-stride loop with `float4` loads, each thread keeps a private `(m, s)`; shuffles and a shared array merge the pairs of a block; each block writes one pair.
2. `softmax_combine`: one block merges the at most 1024 pairs and stores `(max, 1/sum)`.
3. `softmax_write`: the elementwise kernel reads the input a second time and writes `exp(x - max) * (1/sum)` with `float4` stores.

The input is read twice and the output written once: 12 bytes per element, a quarter less than the textbook three passes. Empty threads and blocks keep `m = -INFINITY`; the merge treats such a pair as an identity (otherwise `-inf - -inf` would give NaN).

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work `2N` exps, traffic `12 * N` bytes, span `O(N / (blocks * threads) + log(block size))`. The arithmetic intensity is about 0.33 exp per byte; the SFU units can do far more than the memory can feed, so it stays DRAM-bound.

## Approach 3: Max, sum, write as three atomic kernels
### Intuition
The classic multi-kernel decomposition without pairs: kernel 1 takes block maxima and combines them with one `atomicMax` on an order-preserving integer image of the float; kernel 2 sums `exp(x - max)` with one `atomicAdd` per block; kernel 3 writes the output. It is simple, but the input is read **three** times (16 bytes per element in total).

### Implementation
```include cuda/alt_three_pass.cu
```

## Performance on your GPU
```perf-table
```
N = 20,000,000: 80 MB in and 80 MB out, beyond the 48 MB L2 (the second pass over the input still gets some L2 hits, so the measured rate is a mix). The online version takes 0.394 ms, which is 609 GB/s counting 12 bytes per element (~90% of the DRAM peak). The three-pass atomic version takes 0.522 ms (1.3 times slower): exactly the one extra read. The single-block version needs 15.831 ms, 40.2 times slower than the solution.

## Common mistakes
- **No max subtraction** (or subtracting a max that is not the global one): `exp` overflows to `inf` for inputs above ~88 and every output is `NaN`; the tests with values around 1000 catch it (*Wrong Answer*).
- **Forgetting the rescale** in the online update or in the pair merge (`s = s + exp(x - m)` after `m` changed): the sum is too large by a data-dependent factor (*Wrong Answer*, caught by the wide-range and ascending-like tests).
- **Initialising the maximum with 0** (e.g. `m = 0`): for all-negative inputs like the `[-1000, -900]` test `exp(x - 0)` underflows to zero and the output is `0/0 = NaN` (*Wrong Answer*).
- **`-inf - -inf`**: merging two empty pairs without a guard produces NaN that poisons the block (*Wrong Answer*).
- **Dropping the `N % 4` tail** of the `float4` loops (*Wrong Answer*), or a missing `__syncthreads()` between the shared-array writes and reads (*Race Detected*).
- **Reusing a single scratch buffer without reinitialising** accumulators for the atomic version: `atomicAdd` onto a stale sum from the previous call (*Wrong Answer* from the second call on).

## Going further
Online softmax is why FlashAttention never materialises the `N x N` score matrix: each tile of keys updates a running `(m, s)` and rescales the partial output accordingly (see [Softmax Attention](#/arena/softmax-attention)). For a batch of rows ([Row-wise Log-Softmax](#/arena/log-softmax-rows)) a row fits into one block and no cross-block pass is needed. Fused cross-entropy ([Cross-Entropy](#/arena/cross-entropy)) merges the log-sum-exp with the label lookup so the softmax is never written out.
