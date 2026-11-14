## Overview
Many queries over one array share a lot of work. The prefix sums `P[i] = A[0] + ... + A[i]` turn any range sum into a difference: `sum(l..r) = P[r] - P[l-1]` (with `P[-1] = 0`), so after one pass over the array every query costs two lookups, whether its range has 3 elements or 3 million. The whole problem is therefore "build `P` fast" ([Puzzle 13](#/puzzles/p13_prefix_sum_blocks), [Prefix Sum](#/arena/prefix-sum)) plus a trivial gather kernel, and getting the corner cases right:

- `l = 0`: there is no `P[-1]`, use 0.
- `l = r`: a single element, `P[r] - P[r-1]`.
- `l > r`: an **empty** range whose answer is 0. The formula `P[r] - P[l-1]` would give minus the sum of the elements between `r` and `l`, which is wrong.

Why the integers? With arbitrary floats, `P[r] - P[l-1]` subtracts two numbers that can be millions while the answer is a handful: a float prefix sum of 16 million elements has an absolute error of the order of 1, which destroys a short range's sum. Real systems accumulate in double or use blocked prefix sums (a prefix per tile plus a local sum). Here the data are small integers whose partial sums stay below `2^24`, so float arithmetic is exact and any order of additions agrees.

## Approach 1: add up each range directly
### Intuition
One block per query: its threads stride over `A[l..r]`, add, and reduce. No preprocessing.

### Implementation
```include cuda/naive.cu
```

### Complexity
Work and memory traffic equal the **sum of the range lengths**, `O(Q * N)` in the worst case. With 4096 queries of which half average a third of a 16M-element array that is about 40 GB of loads (the 48 MB L2 serves part of them); with short queries it is fine (a million queries of up to 1024 elements are 2 GB). It is the best method only when queries are few and short.

## Approach 2: reduce-then-scan, then answer
### Intuition
Compute the prefix sums with the three-kernel reduce-then-scan (tile sums, a scan of the tile sums, a tile scan with the offsets); then one thread per query does the two lookups.

### Implementation
```include cuda/alt_reduce_then_scan.cu
```

### Complexity
Reads `A` twice and writes `P` (12 bytes per element), plus `12 * Q` bytes for the queries, with a random 2-load pattern per query that the L2 cache serves well for the short-range case.

## Approach 3: single-pass look-back scan, then answer
### Intuition
Use the decoupled look-back scan (the solution of [Prefix Sum](#/arena/prefix-sum)), which reads the input once and writes `P` once (8 bytes per element), followed by the same query kernel. The look-back scan needs its status words cleared on every call (a `cudaMemset` of a few hundred KB) and a scratch array of `N` floats for `P`, both allocated once and reused.

### Implementation
```include cuda/solution.cu
```

### Complexity
`8N` bytes for the scan plus `12Q` for the queries. Beyond that: the scan could be skipped for the tiles that no query touches, or the prefix of tile totals could be stored with one local sum per query (a two-level scheme that avoids the full `P`); for huge `N` and few queries that would win.

## Performance on your GPU
```perf-table
```
N = 16M, Q = 4096 arbitrary queries: the solution takes 0.214 ms and the direct method 27.578 ms (128.9 times slower: every query re-reads millions of elements). N = 16M, Q = 1M short queries (length up to 1024): 0.449 ms against 2.412 ms (5.4 times), a much smaller gap because the ranges are short, but the scan still wins since a query costs two lookups instead of up to 1024 loads. The reduce-then-scan variant is 1.5 and 1.2 times slower, the cost of reading `A` twice.

## Common mistakes
- **Not handling an empty range** (`l > r`): `P[r] - P[l-1]` is nonzero; the answer must be 0. Both examples contain one. *Wrong Answer*.
- **Reading `P[l-1]` for `l = 0`**: an out-of-bounds read, usually a garbage value (here the harness's guard bytes gave 2.9e-16 instead of 0). *Wrong Answer*, and *Memory Error* when it crashes.
- **Treating `r` as exclusive** (`P[r] - P[l]`, or looping `i < r`): off by one element on every query. *Wrong Answer*.
- **Stale scratch**: the look-back status words must be cleared at every call, or the second call sees `PREFIX` flags from the first (*Wrong Answer*); a scratch buffer that is only allocated for the first (small) `N` and never regrown is overrun by larger tests (*Wrong Answer* or a crash).
- **A launch with too few blocks** (`Q / 256` instead of the rounded-up count): for `Q < 256` the grid is empty (*Runtime Error*), for other `Q` the last queries are never answered.
- **Float precision with general data**: not tested here (the data are exact integers), but a float prefix sum of arbitrary data subtracts large numbers; prefer double accumulation or a blocked prefix when the answers are small.

## Going further
The same idea in 2D is the [Integral Image](#/arena/integral-image) (rectangle sums in four lookups); in 1D with updates it becomes a Fenwick tree or segment tree, which are hard to parallelise; with min/max instead of sum you cannot subtract, and the equivalent structure is a sparse table. Databases use prefix sums over columns for window aggregates and for turning predicates into output positions (see [Stream Compaction](#/arena/stream-compaction)). Related: [Prefix Sum](#/arena/prefix-sum), [Segmented Prefix Sum](#/arena/segmented-prefix-sum).
