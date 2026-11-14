## Overview
MoE dispatch is a **stable counting sort** with `E` buckets followed by a **row gather**. [MoE Top-k Gating](#/arena/moe-topk-gating) produces the expert ids; this step permutes the token rows so that each expert sees a contiguous block. The ingredients are the histogram and the exclusive scan from [Histogram](#/arena/histogram) and [Prefix Sum](#/arena/prefix-sum) and the compaction idea from [Stream Compaction](#/arena/stream-compaction): the slot of a token is a prefix count, the number of earlier tokens with the same expert plus the offset of the expert.

The bytes: reading `x` once and writing `y` once is `8 · T · H` bytes; the expert ids and the two small arrays add 12 bytes per token. For `H = 64` the rows are 97% of the traffic, so the goal is to run the *ranking* at memory speed and then copy rows with wide, coalesced accesses (the floor on this card is `8 · T · H / 672 GB/s`).

The difficulty is **stability**, not the counting. Giving every token a slot with `atomicAdd(&cursor[expert], 1)` is simple and fast, but the order in which threads reach the atomic is not the token order, so tokens inside an expert end up shuffled: it is an unstable sort, and the exact comparison fails it on the very first multi-block test.

## Approach 1: one thread per expert (naive)
### Intuition
Thread `e` scans the whole expert array and counts how many tokens it owns; a single-thread scan turns the counts into offsets; thread `e` scans the array again and writes the index of each of its tokens, in order, at its own serial cursor. Stable by construction because each expert is handled by exactly one thread walking the tokens in order. Then a grid-stride kernel copies the rows.

### Implementation
```include cuda/naive.cu
```

### Complexity
Every one of the `E` threads reads all `T` ids twice: `2 · E · T` reads (the loads are broadcast within a warp, so they are cheap per read), but the parallelism is only `E` threads and each does `2 · T` dependent-looking iterations. With few experts (`E = 8`) only 8 threads run, for 78 ms at `T = 2M`. The row gather afterwards is a plain gather at a modest fraction of the bandwidth.

## Approach 2: chunked counting sort with warp matches (the solution)
### Intuition
Split the tokens into chunks of 512 and give each chunk to one warp. A warp processes 32 tokens at a time and **never needs an atomic**:
1. **Count**: `__match_any_sync(mask, e)` returns, for each lane, the set of lanes in the warp that hold the same expert. The lowest lane of each group adds the group's size to a private shared-memory counter table for the warp (`E` counters). It does not matter that all 32 lanes may hold the same expert: the group size is added once. Result: `cnt[chunk][e]`.
2. **Scan**: one block per expert turns `cnt[.][e]` into an exclusive prefix over chunks (how many tokens of expert `e` come from earlier chunks), and one small kernel scans the per-expert totals into `offsets`.
3. **Scatter**: each warp initializes its table to `offsets[e] + (earlier chunks)`, walks its chunk again in the same order, and assigns the slot `table[e] + popc(group & lanes_below_me)`: the number of earlier tokens of the same expert in this chunk, which is exactly their rank. The group leader advances the table by the group size. So the slot is the stable one by construction. The warp writes `src[slot]`, then copies the 32 rows with all lanes sharing the work (a flat loop over `32 rows × H/4` `float4` items, using `__shfl_sync` to fetch the token and slot of each item).

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(T)` work for counting and ranking (two reads of the ids), `O(E · T/512)` for the count table and its column scan (for `T = 1M`, `E = 64`: 125k entries), and `8 · T · H` bytes for the rows. The per-warp table is `4 · E` bytes of shared memory, 4 KB at `E = 1,024`; 8 warps per block use 32 KB. The chunk size trades the size of the count matrix against the number of warps: 512 tokens gives about 2,000 warps for a million tokens.

## Performance on your GPU
```perf-table
```
Measured on this RTX 4070 Ti SUPER: 1.03 ms for `T = 1M, H = 64, E = 64` (8.2e8 bytes, 511 GB/s: 76% of the 672 GB/s peak), 1.05 ms for `T = 2M, H = 32, E = 8` with half of the tokens on one expert (also 511 GB/s: the skew costs nothing) and 1.10 ms for `T = 500k, H = 128, E = 1,024` (471 GB/s). The thread-per-expert version needs 33.6, 78.1 and 17.5 ms (33, 74 and 16 times slower). All three working sets are 100 to 500 MB, above the 48 MB L2, so these are DRAM numbers.

## Common mistakes
- **An atomic cursor per expert** (the standard "unstable" dispatch): the grouping is valid but the order inside an expert is arbitrary. Wrong Answer on the first multi-block test (3 of 23 pass); the token order at `E = 1` is a good detector since the correct answer is the identity.
- **Inclusive scan for `offsets`** (or an exclusive scan that includes the current expert): Wrong Answer on Example 1; with the naive's single-thread loop it even writes past the end of `src` (Runtime Error).
- **Rank off by one**: counting the lane itself in the group (`(2u << lane) - 1` instead of `(1u << lane) - 1`): Wrong Answer on Example 1.
- **Ignoring earlier chunks** (the scatter table starts at `offsets[e]` for every chunk): chunks overwrite each other; Wrong Answer on the first test with more than one chunk, or on the first multi-warp one (3 of 23 pass).
- **Padding lanes counted**: filling the last partial group of 32 with expert 0 instead of an impossible value makes them part of expert 0's group, so counts are too large: Wrong Answer on Example 1.
- **A forgotten `carry` in the column scan** (the running total over chunks): all totals are 0, so `offsets` are 0. Wrong Answer on Example 1.
- **Copy details**: using the `float4` path when `H` is not a multiple of 4 (Wrong Answer on Example 1: the copy reads and writes the wrong elements), indexing `x` by the output slot instead of the token (`x[slot]`, here only in the `float4` path: Wrong Answer on the first test whose `H` is a multiple of 4, 13 of 23 pass), and not writing `src` (Wrong Answer on Example 1).
- **Per-warp tables sized for 512 experts**: the tests with `E = 1,024` write past shared memory (Runtime Error, 11 of 23 pass).
- **Warp-level hazards**: removing the `__syncwarp()` between reading the table and the leader's update of it gave correct outputs in my run but `racecheck` reported it (Race Detected); the warp executes in lockstep in practice, but since Volta that is not guaranteed.

## Going further
- **Use the dispatch in a real MoE layer**: the next kernel runs each expert's MLP on rows `offsets[e] .. offsets[e+1]-1` as a grouped GEMM (variable `M` per group; see [GEMM](#/arena/gemm) and [Batched Matmul](#/arena/batched-matmul)), then a combine step scatters the rows back using `src` and multiplies by the gate weights. Many implementations also drop tokens beyond an expert capacity, which is what makes the stable order matter.
- **Large `E`** (thousands of experts, as in fine-grained MoE): the per-warp counter table no longer fits; use a block-wide table, several passes over bits of the expert id ([Radix Sort](#/arena/radix-sort)), or sort the (expert, token) pairs.
- **Fuse with the router**: the top-k gating kernel already has the expert id in registers and can write the per-chunk counts directly.
