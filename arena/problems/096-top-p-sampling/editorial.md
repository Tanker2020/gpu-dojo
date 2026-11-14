## Overview
Top-p sampling picks the next token from the smallest set of tokens whose probabilities add up to `p`, then samples inside that set. The textbook recipe is "sort the row, prefix-sum it, find the cut, sample", and a sort per row of 100,000 weights is a lot of work for a question that needs only **two positions in the sorted order**: where the cumulative mass first reaches `p · S`, and where it first exceeds `u · Nm`.

The key observation is that tokens with the same weight form a group, and the sorted order is just the groups from the heaviest weight down, each group in index order. So locating "the first position whose cumulative mass reaches `tau`" is a *selection* problem: find the weight `t*` of the group where the running mass from the top crosses `tau`, the mass `A` of everything heavier than `t*`, and then the `j`-th token of weight `t*` in index order, with `j = ceil((tau - A) / t*)`. That is the same idea as radix selection in [Top-K](#/arena/top-k) and the digit histograms of [Radix Sort](#/arena/radix-sort) and [Histogram](#/arena/histogram), applied to *mass* instead of counts. The problem keeps the arithmetic exact on purpose (integer weights, dyadic `p` and `u`) so that the answer does not depend on summation order and the tie rule can be checked exactly.

The two targets are `tau1 = ceil(p · S)` (the nucleus; its mass is `Nm = A1 + j1 · t1`) and `tau2 = floor(u · Nm) + 1` (the sample; "strictly greater than `u · Nm`" for an integer sum is "at least `floor(u · Nm) + 1`").

## Approach 1: bisection on the weight value (naive)
### Intuition
`t*` is the largest `t` such that the mass of all tokens with weight `>= t` is at least `tau`. That predicate is monotone in `t`, so binary-search it over `[1, 65536]`: 17 iterations, each a pass over the row with a block reduction. Then one more pass for `A`, and a pass that finds the `j`-th token of weight `t*` (block-wide ballot and prefix count, in index order). It needs no shared-memory histograms and no sort, and it is already correct.

### Implementation
```include cuda/naive.cu
```

### Complexity
`2 · 18 + 2` passes over the row per row, i.e. about 40 reads of `V` weights, each pass ending in a block reduction (two `__syncthreads`). The first pass comes from DRAM, the others hit L2 (a 131,072-weight row is 512 KB; the whole 256-row matrix is 134 MB, more than the 48 MB L2, but a row is re-read many times in a row by one block). Total work is `O(B · V · 40)` and the synchronizations dominate for short rows.

## Approach 2: radix select on the weight bits (the solution)
### Intuition
Replace the 17 binary-search steps by 3 passes of a radix select. Weights are below `2^18`, so use three 6-bit digits, most significant first. In pass `d`, among the tokens whose higher digits equal the digits chosen so far, build a histogram of **mass** (the sum of the weights, not the count) per value of the current digit; then scan the 64 bins from the top, adding up mass, and take the first bin where the running total (including the mass `A` accumulated from earlier passes) reaches `tau`. The mass of the bins above the chosen one is added to `A`. After the third pass the chosen digits spell `t*` and `A` is the mass of everything heavier. Then the same ballot-and-count scan as in Approach 1 returns the `j`-th token of weight `t*` in index order.

Details that matter:
- **One block per row** (256, 512 or 1024 threads depending on `V`, as a template parameter so loop strides are compile-time constants).
- **Per-warp histograms**: 32 warps × 64 bins in shared memory. Atomics only collide inside a warp; a single shared histogram would serialize every lane that hits the same bin (almost all non-zero weights share bin 0 of the lower digits). Zero weights are skipped.
- **Two selections per row**: the first gives the nucleus mass, the second gives the sample. Everything is integer arithmetic; `p · S` and `u · Nm` are evaluated in `double` (exact here).
- The tie scan exits as soon as the `j`-th match is found.

### Implementation
```include cuda/solution.cu
```

### Complexity
Per row: one pass for the total `S`, 3 + 3 histogram passes, and a partial scan: 8 reads of the row instead of about 40, and no block reduction per pass beyond the 64-bin combine. Shared memory is 8 KB for the histograms. Reads from DRAM happen once per row; the other passes are L2 hits.

## Performance on your GPU
```perf-table
```
Measured on this RTX 4070 Ti SUPER: 0.65 ms for 256 rows of 131,072 (the zipf-like vocabulary), 0.49 ms for 1,024 rows of 32,768 (flat rows with huge tie groups) and 0.66 ms for 4,096 rows of 8,192. The bisection takes 1.94, 1.86 and 2.18 ms (3.1 to 4.0 times slower, "slow"). Each benchmark matrix is 134 MB (above the 48 MB L2). As a rough bound, 8 passes over 134 MB in 0.65 ms is an effective 1.6 TB/s, which is L2 speed rather than DRAM speed; this is arithmetic, not a profiler result. The kernel is far from the 672 GB/s DRAM peak in the "useful bytes" sense (207 GB/s) because the row is read about 8 times and each pass depends on the previous one. A sort-based version (segmented radix sort of the keys, then a prefix sum) was not written for this problem, so there is no measurement of it; it has to move every weight and index through several passes where the selection only needs a few histograms.

## Common mistakes
- **`>=` instead of `>` when sampling** (`c_k >= u · Nm` instead of `c_k > u · Nm`): Wrong Answer on Example 1 (0 of 24 pass). With `u` a multiple of 1/256 the cumulative sums land on the threshold regularly, so the tests include it everywhere (Example 2 and the all-ones rows with `u = b / 256`).
- **`>` instead of `>=` when choosing the nucleus** (`floor(p · S) + 1` instead of `ceil(p · S)`): includes one token too many when the threshold lies exactly on a cumulative sum; Wrong Answer on the dedicated test (2 of 24 pass), invisible on the random rows until `p · S` happens to be a prefix sum.
- **Tie order**: taking the `(j+1)`-th tie, the `j`-th from the *end* of the row (highest index first), or `floor` instead of `ceil` in `j`: Wrong Answer on Example 1 or on the first random row (0 to 10 of 24 pass).
- **Nucleus mass**: using the full row total `S` instead of `Nm` in `u · Nm` (forgetting that the sample is renormalized inside the nucleus): Wrong Answer on Example 2.
- **Radix select details**: a 5-bit digit mask (wrong as soon as a weight is 32 or more; 8 of 24 pass), starting at bit 6 instead of bit 12 so the top bits of large weights are ignored (6 of 24 pass: the two-token rows with weight 32768), or bisection with `hi = 65535` (the largest allowed weight, 65536, is not found; 7 of 24 pass).
- **Counting ties wrongly across tiles**: not carrying the running count from one block-wide tile of the row to the next (`base`): fine for rows up to the block size, Wrong Answer on longer rows (9 of 24 pass).
- **Missing `__syncthreads()` after the histogram atomics**: Wrong Answer in my runs (10 of 24 pass), but the verdict of a race is timing-dependent.
- **Not a bug, although it looks like one**: computing `p · S` and `u · Nm` in `float` (`ceilf(p * (float)S)`) is Accepted, because the inputs are built so the products are exact. Leaving out the clamp `tau1 >= 1` is also Accepted here: for `p = 0` the radix select falls through to an empty group, `Nm` becomes 0, and the second selection returns the top token, which is the right answer by luck. Do not rely on either in code that has other inputs.

## Going further
- **Real sampling** works on probabilities in `float` or `half` after a softmax with a temperature; there the cumulative sums round, and implementations differ in the last token at the boundary (the usual fix is to define the cut by a threshold on the probability found by a bisection or a partial sort, as in [Top-K](#/arena/top-k) kernels). Here the exact rule was chosen so that you can test it.
- **Combine with top-k**: many decoders first cut to the top `k` (see [MoE Top-k Gating](#/arena/moe-topk-gating)) and apply `p` inside those; the radix select above is the same machinery as a k-th value selection.
- **One block per row vs many rows per block**: for short rows (`V <= 4,096`) a warp per row with the histograms in registers is better; for 1M-token vocabularies a row needs several blocks and a two-level histogram.
- **Counting by value**: because the weights are bounded integers (here at most 65,536), a single 65,537-bin histogram per row would give `t*` in one pass at the cost of far more shared memory or global atomics; the 6-bit digits trade passes for memory.
