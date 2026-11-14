## Overview
A comparison sort needs `N log N` comparisons, but integers have *digits*, and a **radix sort** never compares two keys. The least-significant-digit (LSD) version sorts by the lowest digit first, then by the next one, and so on, and every per-digit sort must be **stable** (keys with equal digits keep their previous relative order). After the last digit the array is sorted, because the later digits dominate and the earlier ones break ties. With 8-bit digits a 32-bit key needs 4 passes, and each pass is a *counting sort*: a histogram of the digit, an exclusive scan of the 256 counts (where does each digit's block of the output start?), and a scatter in which a key goes to `start[digit] + (number of earlier keys with the same digit)`.

On a GPU every piece is a puzzle you have met: the histogram ([Puzzle 21](#/puzzles/p21_histogram)), the scan ([Puzzle 13](#/puzzles/p13_prefix_sum_blocks)), and a scatter whose destination needs a *stable rank*. The real design question is the memory traffic. Each pass must read every key and write every key (8 bytes per key), so four passes are at best 32 bytes per key; for 50 million keys that is 1.6 GB, about 2.4 ms at the 672 GB/s of this GPU. Everything below is a different way of getting close to that, or of being much further from it.

## Approach 1: one bit per pass (a stable partition, 32 times)
### Intuition
The simplest radix sort has a 1-bit digit: one pass is a stable *partition* (all keys whose bit is 0 first, then the keys whose bit is 1). That is stream compaction twice: count the zeros of every block, scan the per-block counts, and let each block scatter its keys to the position given by a block-local scan of the flags. 32 bits means 32 passes of three kernels.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(32 N)` work and 12 bytes of traffic per key per pass (count reads 4, scatter reads 4 and writes 4), i.e. 384 bytes per key, about 19 GB for 50 million keys. It is not slow *per byte* (19 GB in 44.7 ms is about 430 GB/s); it simply moves twelve times more bytes than necessary, because the digit is 8 times narrower than it could be and every pass reads the data twice.

## Approach 2: 8-bit digits, count / scan / scatter
### Intuition
Use a digit of 8 bits (256 buckets) and four passes. Cut the array into tiles of 4096 keys. Pass `p`: (1) every tile counts its 256 digits and writes them to a **digit-major table** `counts[digit][tile]`; (2) an exclusive scan of the whole table gives, for every `(digit, tile)`, the output position of the tile's first key with that digit (digit-major order means "all smaller digits first, then earlier tiles first", which is exactly the stable order); (3) every tile ranks its own keys and scatters them.

The stable rank inside a tile is the interesting part. Give each warp a contiguous chunk of 512 keys and process it 32 keys at a time. `__match_any_sync(digit)` returns the mask of lanes holding the same digit, so the rank among equal digits within the 32 keys is the popcount of the lower lanes in that mask, and the lowest lane of each group updates a per-warp, per-digit counter in shared memory (no atomics, since a warp is in lockstep). After the warp loop, an exclusive prefix over the 8 warps gives a block-wide stable rank. The tile then writes its keys into shared memory in sorted order, and consecutive threads write consecutive sorted positions, so keys with the same digit leave as one contiguous run.

### Implementation
```include cuda/alt_three_kernel.cu
```

### Complexity
Per pass the input is read twice (count and scatter), the output written once, and the 3-million-entry table is written, scanned (three more small kernels) and read. About 12 bytes per key plus table traffic, four passes: 9.2 ms for 50 million keys, 2.2 times slower than the best version.

## Approach 3: one kernel per pass with decoupled look-back
### Intuition
The scan in approach 2 exists only to tell each tile where its digits start. A tile can find that out by itself, the way a single-pass prefix sum does ([Problem 41](#/arena/prefix-sum)): every tile publishes its 256 digit counts ("local aggregate" flag), then *looks back* at the tiles before it, digit by digit, adding their counts until it meets a tile that has already published an **inclusive** total (everything up to and including that tile); it then publishes its own inclusive total for the tiles after it. Combined with the start of each digit in the whole array (a histogram of all four digits of every key, computed once in a single read of the input at the beginning and scanned over 4 x 256 numbers), the tile knows exactly where to write.

Two details make it correct. Tiles are numbered with an `atomicAdd` on a counter at the start of the kernel, **in the order blocks actually begin**, so a tile only ever waits for tiles that are already running (numbering by `blockIdx.x` would work on most GPUs most of the time, but nothing guarantees that lower blocks start first). And the look-back state (flag in the two top bits, count in the other 30) is one 32-bit word, written with a single volatile store so a reader never sees a flag without its value.

Each pass now reads the keys once and writes them once: 8 bytes per key.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(4 N)` work, `4 x 8 + 4 = 36` bytes per key (four passes plus the histogram read), 1.8 GB for 50 million keys. Measured 3.8 ms, about 470 GB/s of actual traffic, 70% of the DRAM peak. Skewed keys do not change much (3.6 ms with 90% equal keys): the ranking is by warp-level matching, so a popular digit costs nothing extra, whereas a design built on shared-memory atomics would serialize.

## Performance on your GPU
```perf-table
```
The table's GB/s column counts only 8 bytes per key (one read and one write of the whole array), so it understates the real traffic of a 4-pass sort by a factor of 4.5. Compare the milliseconds: 1-bit passes are about 12 times slower than the look-back sort, the three-kernel digit sort about 2.2 times.

## Common mistakes
- **Not stable.** Ranking equal digits in reverse order inside a tile breaks the invariant that makes LSD radix sort work: Wrong Answer on Example 1.
- **A wrong global histogram**: counting the top byte with 7 bits (a "signed byte" slip) shifts every digit start above 127: Wrong Answer on Example 2, which has keys with a top byte of 255.
- **Look-back that stops at the first published *aggregate***, instead of continuing until an *inclusive* total is found: the tile misses all earlier tiles. Wrong Answer, first on the tests with several tiles (7 of 20 pass).
- **Not clearing the look-back flags between passes**: pass 2 reads pass 1's finished flags and takes stale counts. Wrong Answer on the first multi-tile test (N = 4097).
- **No tail guard** (treating the padding keys of the last tile as real): out-of-bounds reads and invented keys, Wrong Answer. **A missing barrier** after the shared-memory initialization lets threads read the tile number before it is written: Runtime Error.
- **Ending in the wrong buffer** (the ping-pong between `tmp` and `output` starts one pass off): the output holds the result of pass 3. Wrong Answer.
- An arithmetic instead of a logical shift when extracting the digit is *harmless here* (an `int` shift followed by `& 255` gives the same low 8 bits); it is a bug only if the digit is not masked. This variant was Accepted, deliberately not a test failure.
- Naive: sorting from the most significant bit down, or putting the ones first, is Wrong Answer.

## Going further
- **Skip passes** whose digit is the same for every key (all keys below 65536 need only two passes); the histogram tells you for free. This solution does not, which is why the 90%-equal test is not faster.
- **Wider digits** (11 bits, three passes) trade fewer passes against 2048 buckets per tile and less shared memory for the stable ranking. Real libraries tune this per architecture.
- **Key-value sorting** carries a payload through every pass (more bytes, same structure); **segmented sort** sorts many independent arrays. [Problem 85](#/arena/sort-floats) sorts floats by transforming them into sortable integers, and [Problem 105](#/arena/out-of-core-sort) sorts more data than fits in device memory.
- The single-pass-per-digit design is the one in CUB's `DeviceRadixSort` (the "onesweep" algorithm) and in Thrust's `sort`; merge sorts ([Problem 63](#/arena/merge-sorted)) are what you use when keys can only be compared, not split into digits.
