## Overview
Argmax is a reduction, but over *pairs* `(value, index)` instead of plain numbers. The only subtlety is the combine operator: take the larger value, and on equal values take the **smaller index**. That operator is associative and commutative, so a thread, a warp, a block and a grid can combine their pairs in any order and still agree with the sequential scan that returns the first maximum. Like [Reduction Sum](#/arena/reduction-sum) the kernel is memory-bound (4 bytes read per element, one compare), so the whole game is moving the 160 MB through the memory system at full speed. It uses the warp-shuffle skeleton of [Puzzle 17](#/puzzles/p17_warp_sum) and the multi-block structure of [Puzzle 18](#/puzzles/p18_reduce_sum).

The tests are built around the tie-breaking rule: an input with only ten distinct values has about 100,000 copies of the maximum spread over every block; all-equal data must return index 0; ascending data puts the answer in the last block; and `-0.0 == +0.0` must count as a tie.

## Approach 1: One block
### Intuition
One block of 1024 threads: thread `t` scans `t, t + 1024, ...` keeping its best pair, then a shared-memory tree combines the 1024 pairs with the tie-breaking operator. No inter-block communication is needed, so it is the easiest correct version.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `N` compares, traffic `4 * N` bytes (the minimum). But the block lives on **one** of the 66 SMs, which can only keep a limited number of loads in flight: the kernel reaches 15 GB/s of the ~672 GB/s the memory could deliver.

## Approach 2: Two kernels with per-block pairs
### Intuition
1. **Per thread:** a grid-stride loop (about 1024 blocks of 256 threads) over `float4` loads. Inside one thread the indices only increase, so a strict `>` already keeps the *first* of the thread's own ties.
2. **Per warp and block:** `__shfl_down_sync` moves the value and the index (two separate shuffles) and the `better()` operator decides. The 8 warp results go through a small shared array.
3. **Across blocks:** each block writes its pair to a scratch buffer; a second kernel with one block reduces the at most 1024 pairs and writes `output[0]`.

Initialising with `-INFINITY` and index `INT_MAX` makes empty threads lose every comparison, including against real `-FLT_MAX` data, and means that "all values negative" needs no special case.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work `N`, traffic `4 * N + 8 * blocks` bytes, span `O(N / (blocks * threads) + log(block size))`. Arithmetic intensity is a fraction of a FLOP per byte: DRAM-bound.

## Approach 3: Pack the pair into one 64-bit atomic
### Intuition
If the pair fits in one integer whose *unsigned order is the combine order*, the cross-block step becomes a single `atomicMax` on a 64-bit word and the second reduction kernel disappears. Put an order-preserving integer image of the float in the high 32 bits and `~index` in the low 32 bits: larger value wins, and for equal values the smaller index has the larger `~index`. Each warp issues one `atomicMax` at the end (8192 in total).

Two details make this version tricky: the float-to-key mapping (flip all bits of negative floats, only the sign bit of non-negative ones) and `-0.0`, which has a different bit pattern than `+0.0` although it compares equal. Without canonicalising `-0.0` to `+0.0` the key order disagrees with the float order, and the *signed zeros* test catches it. A small `decode` kernel turns the winning key back into an index.

### Implementation
```include cuda/alt_packed_atomic.cu
```

## Performance on your GPU
```perf-table
```
The input is 160 MB (N = 40,000,000, far beyond the 48 MB L2). The two multi-block versions run at 0.251 ms and 0.252 ms, about 638 GB/s or 94% of the ~672 GB/s DRAM peak, so there is nothing left to gain; the packed-atomic version even matches with plain scalar loads, because 1024 blocks of 256 threads already have enough independent loads in flight. The single-block version takes 10.616 ms, 42.3 times slower: one SM cannot pull data fast enough.

## Common mistakes
- **Ties resolved towards the larger index** (`i > bi` in the combine, or `>=` in the per-thread scan): the answer is a valid maximum but not the first one, so tests with repeated maxima fail (*Wrong Answer*).
- **Initialising the running maximum with 0** instead of `-INFINITY`/the first element: on all-negative data no element ever beats it and the kernel returns a garbage index (*Wrong Answer*).
- **Forgetting the tail** when using `float4` loads (`N % 4` leftover elements) or reducing only the first partial result of the second kernel (*Wrong Answer*).
- **Treating `-0.0` and `+0.0` as different** in the packed-key version (*Wrong Answer*, only the signed-zero test sees it).
- **A missing `__syncthreads()`** between writing the per-warp pairs and reading them: racecheck flags the hazard even if the output happens to be right (*Race Detected*).
- **Comparing the value only after the shuffle** (taking the other lane's index whenever its value is larger-or-equal): a hidden tie-break bug that passes random data and fails the ties tests.

## Going further
Argmin, arg-max-with-value, top-1 per row ([Row-wise Argmax](#/arena/row-argmax)) and top-k ([Top-K Selection](#/arena/top-k)) all use this pair-combine skeleton. CUB exposes it as `DeviceReduce::ArgMax` with a key-value pair type and the same lowest-index tie rule. Think about how you would extend the 64-bit key trick to 64-bit values (it does not fit: you need a lock-free 128-bit compare-and-swap or a two-kernel scheme) and what happens to NaNs, which the tests exclude on purpose.
