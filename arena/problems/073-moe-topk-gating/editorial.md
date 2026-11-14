## Overview
In a Mixture-of-Experts layer a small **router** decides which experts process each token. It computes `E` logits per token (one per expert), takes a softmax, keeps the `k` largest probabilities (typically `k = 2` of `E = 8…256`), and renormalizes them to sum to 1; those weights mix the chosen experts' outputs. Two facts simplify the arithmetic: the softmax is monotone, so the top-k by probability are the top-k by logit; and the softmax denominator over all `E` experts cancels in the renormalization, so the weights are just a softmax over the `k` selected logits. Subtracting the largest selected logit before `exp` keeps logits like ±1000 from overflowing.

What makes the problem interesting is the shape of the work: each token needs only a *tiny* selection (`E ≤ 512` values, `k ≤ 8` winners) but there are millions of tokens, so the cost is the memory pattern and the thread mapping, not the arithmetic. **Ties** need a rule that every part of the kernel applies identically: equal logits go to the lower expert index. Background: [Puzzle 17](#/puzzles/p17_warp_sum) (warp shuffles); the general-purpose version of this operation is [Top-K](#/arena/top-k).

## Approach 1: one thread per token
### Intuition
Each token is independent, so give it a thread. The thread makes `k` passes over its row, each time picking the largest logit that was not chosen before (strict `>` keeps the first, i.e. lowest, index on ties).

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(T·E·k)` work, all serial per token (plus up to `k` extra comparisons per element to skip chosen experts). A warp's 32 threads read 32 rows `E` floats apart, so no load is coalesced and the same cache lines are fetched again in every pass. For `E = 64, k = 2` it is only 1.6 times slower than the solution (the rows are short); for `E = 256, k = 8` it is 10 times slower.

## Approach 2: one warp per token, 16 register slots
### Intuition
A warp reads a row coalesced (lane `l` holds experts `l, l+32, ...` in registers) and finds the winners one at a time: each lane takes the best of its own values, then five `__shfl_xor_sync` steps find the best (value, index) pair of the warp; the owner of the winner overwrites its slot with −∞ and the next round starts. "Better" is `value >` or (`value ==` and `index <`), applied both inside the lane and in the shuffle steps. This version always keeps 16 slots per lane, even for `E = 64` where only two are used.

### Implementation
```include cuda/alt_fixed_slots.cu
```

### Complexity
`O(T·E)` loads plus `k` rounds of `slots` register comparisons and `5` shuffle steps. With a fixed 16 slots the kernel burns 16 compare-and-select per round per lane for nothing when `E ≤ 128`: 2.5 times slower than the best on `E = 64`.

## Approach 3: one warp per token, slots matched to E (the solution)
### Intuition
The same algorithm, templated on the number of slots (1, 2, 4, 8 or 16, whichever covers `E`), with the `k` rounds fully unrolled over their maximum (8) and guarded by `r < k`. All loops then have compile-time bounds, so `v[]` and the selected values stay in registers.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(T·E)` loads (coalesced, 128 bytes per warp per slot), `k · (SLOTS + 5)` selects/shuffles, and `8·T·k` bytes of output.

## Performance on your GPU
```perf-table
```
`T = 1,048,576, E = 64, k = 2` (268 MB of logits): the solution takes 0.480 ms (594 GB/s counted at the logits plus outputs, 88% of the DRAM peak); the 16-slot version 1.20 ms; one thread per token 2.56 ms. `T = 262,144, E = 256, k = 8`: 0.597 ms (478 GB/s), 0.99 ms and 12.0 ms (20 times). Lesson: unrolling away the unused part of a register array is worth a factor of 2.5 here; before the fix the solution ran at 174 GB/s.

## Common mistakes
- **Ties to the higher index**, or an inconsistent rule (`>` in the lane loop but `better()` in the shuffle): *Wrong Answer* on the very first example, which contains a tie.
- **No max shift in the softmax** (`exp(logit)` of logits near 1000): `inf / inf = nan`. The test with logits in [−1000, 1000] catches it. *Wrong Answer*.
- **Not renormalizing** (returning `exp(l - lmax)` or the softmax over all experts): *Wrong Answer*.
- **Forgetting to remove a winner** from the candidates: the same expert is chosen k times. *Wrong Answer*.
- **Reading past the end of a row** when `E` is not a multiple of 32 (no `e < E` guard on the load): the values are masked later, but the loads read the next row or beyond the array; *Memory Error* (outputs correct).
- **Output order**: position 0 must hold the best expert; an ascending list (or the order in which lanes finish) fails. *Wrong Answer*.
- **Naive version with `>=`** keeps the last index on ties: *Wrong Answer*; skipping the "already taken" check in later passes repeats an expert: *Wrong Answer*.

## Going further
Real routers are fused into the gating GEMM's epilogue, add load-balancing noise or bias terms (DeepSeek's auxiliary-loss-free routing), restrict the choice to groups of experts, and then compute the per-expert token counts and the permutation that groups tokens by expert (a histogram + scan: [Histogram](#/arena/histogram), [Prefix Sum](#/arena/prefix-sum)). For large `E` or `k` the general selection problem is [Top-K](#/arena/top-k), solved by radix select or bitonic merges. Related: [Softmax](#/arena/softmax).
