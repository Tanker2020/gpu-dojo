## Overview
The sieve of Eratosthenes finds all primes up to `N` by crossing off, for each prime `p ≤ √N`, the numbers `p², p²+p, p²+2p, ...`. It does about `N log log N` operations (roughly `3N` for `N = 10⁸`), nothing but stores, and no division. The sequential version is cache-bound and takes about a second for `N = 10⁸`; the GPU question is how to organize it.

Two observations make it parallel. (1) Only the primes up to `√N` (1229 of them for `N = 10⁸`) are needed to sieve *everything*, and that small list can be computed first, cheaply. (2) Given that list, any range of numbers can be sieved independently of every other range: a **segmented sieve**. Each segment is small enough to live in shared memory, which turns the scattered, DRAM-bound crossing-off of the classic algorithm into on-chip work, with one coalesced write of the result. Further savings come from sieving odd numbers only (one bit per odd number) and from handling small primes (many multiples) and large primes (few multiples) differently.

The output has two parts: the flag bytes `is_prime[0..N]` and the count of primes. The count is produced by a block reduction and one `atomicAdd` per block into a counter that **you** must zero first (the harness fills `count` with garbage).

Background: [Puzzle 18](#/puzzles/p18_reduce_sum) (block reductions and atomics).

## Approach 1: trial division, one thread per number
### Intuition
A number `n` is prime iff no `d` with `d² ≤ n` divides it. One thread per number tests the odd divisors `3, 5, 7, ...` up to `√n` and stops at the first hit.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N√N / log N)` divisions in total for the primes alone (each of the 5.8 million primes below 10⁸ needs up to 5,000 divisions), and a warp waits for its slowest lane: among 32 neighbouring odd numbers there is almost always a prime, so all lanes iterate to `√n`. At `N = 10⁸` it takes **590 ms**, 790 times the solution.

## Approach 2: sieve in global memory
### Intuition
The textbook algorithm: set all flags, then for each prime `p ≤ √N` (found by a first small kernel) cross off `p², p²+p, ...` up to `N`, one block per prime; finally count.

### Implementation
```include cuda/alt_global_sieve.cu
```

### Complexity
`O(N log log N)` stores, but each of the 1229 primes sweeps the whole 100 MB array with a stride of `p` bytes: for `p = 2, 3, 5, ...` every 32-byte DRAM sector is touched many times, and the stores are one byte wide. Different primes hitting the same byte store the same value (0), which is a harmless race in practice. At `N = 10⁸` it takes **18.9 ms**, 26 times slower than the solution, but 31 times faster than trial division. (Hand-tuning the large primes does not change the picture: it is bandwidth, not arithmetic.)

## Approach 3: segmented sieve in shared memory (the solution)
### Intuition
1. A one-block kernel finds the base primes `p ≤ √N` by trial division (numbers below 10,000, so this takes microseconds) and stores them in a list.
2. A block owns `524,288` consecutive numbers. Shared memory holds **one bit per odd number** of the segment (32 KB). The block crosses off the odd multiples of every base prime, starting at `max(p², first multiple of p inside the segment)`. Many primes hit the same 32-bit word, so the clears are shared-memory `atomicAnd`s (no race, and racecheck stays clean).
3. **Small primes** (`p < 64`, 17 of them) have thousands of multiples per segment: all 256 threads work on one prime at a time, thread `t` starting at its `t`-th multiple with stride `256·p` bits. **Large primes** have few multiples: each thread takes whole primes from the list.
4. The block expands its bits into bytes: a thread takes 8 consecutive numbers (4 odd bits), builds an 8-byte word (even positions 0, except the number 2) and issues one coalesced 64-bit store, and counts the set bits with `__popc`. A block reduction and one `atomicAdd` add the block's count to `count`.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(N log log N / 2)` shared-memory operations in total (odd numbers only), `N` bytes of coalesced global writes (the only DRAM traffic), and no division. For `N = 10⁸`: 191 blocks, each doing about half a million atomic clears.

## Performance on your GPU
```perf-table
```
`N = 100,000,000`: the segmented sieve takes 0.747 ms (134 GB/s of output writes; the kernel is limited by the atomic clears, not by DRAM), the global sieve 18.9 ms, trial division 590 ms. `N = 30,000,000`: 0.547 ms, 2.58 ms and 97.8 ms. The solution is almost flat in `N` between 30M and 100M because there are not enough blocks to fill the GPU (58 blocks for 30M on 66 SMs; 10⁸ has 191 blocks).

## Common mistakes
- **Starting at `2p` or `p` instead of `p²`** (when marking multiples): with `p` itself the prime is marked composite (*Wrong Answer*, the first example: `is_prime[3]`). Starting at `3p` (the first odd multiple) is only slower, not wrong.
- **Not clearing the bit for `1`** (or not setting `2`): *Wrong Answer*, the first example.
- **`count` not initialized**: it holds the harness's garbage pattern, so the sum is garbage. *Wrong Answer*, the first example. (`is_prime` is not pre-zeroed either, so every byte must be written.)
- **The `√N` limit off by one** (`R·R < N` instead of `≤`): `N = p²` (121, 1009², 9973²) then leaves `p²` itself marked prime, because the prime `p` is missing from the list. *Wrong Answer* on the `N = 1,018,081 = 1009²` test.
- **First multiple rounded down** (`⌊lo / p⌋·p`): clears a bit before the segment (a negative shared-memory index). *Runtime Error* (invalid shared access).
- **No barrier between the crossing-off and the expansion**: threads read bits other threads have not cleared yet. *Wrong Answer*, e.g. `N = 100,000`.
- **Plain `&=` instead of `atomicAnd`**: two threads read-modify-write the same word and one update is lost: *Wrong Answer* already for `N = 25`.
- **Tail handling for the last, partial group of 8 numbers**: writing all 8 bytes writes past `is_prime`, counting numbers above `N` gives a wrong count. *Wrong Answer* (the canary, and the count).
- **`d·d < n` in trial division** treats every prime square (9, 25, 49, ...) as prime. *Wrong Answer* on the first example.
- **Race detection is not applicable to global-memory sieves**: `racecheck` only watches shared memory. The byte stores of the global sieve are formally a data race with identical values.

## Going further
The fastest sieves go further: they pre-sieve with a wheel (the pattern of multiples of 2·3·5·7 repeats, so it can be copied instead of computed) and keep segments in L1/registers. For huge `N` the output is a bitmap, not bytes; counting and compaction (`primes ≤ N` as a list) then use a prefix sum over the bitmap ([Prefix Sum](#/arena/prefix-sum), [Stream Compaction](#/arena/stream-compaction)). Segmented sieves also find primes in `[10¹², 10¹² + 10⁸]` without computing everything below. Related: [Histogram](#/arena/histogram) (atomics into shared memory), [Reduction](#/arena/reduction-sum).
