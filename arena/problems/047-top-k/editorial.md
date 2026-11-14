## Overview
For `k <= 64` a full sort wastes almost all of its work. What you actually need is the *threshold*: the value of the `k`-th largest element. Once you know it, one pass collects the winners. Finding the threshold without ordering the data is a *selection* problem, and a classic GPU answer is **radix select**: decide the threshold one byte at a time, using histograms. The histogram building block comes from [Puzzle 21](#/puzzles/p21_histogram), and warp-level cooperation from [Puzzle 17](#/puzzles/p17_warp_sum).

## Approach 1: k rounds of "find the maximum below the last winner"
### Intuition
Pack every element with its index into a 64-bit integer (an order-preserving 32-bit key of the float in the high half, the inverted index in the low half). The largest packed value is the winner of round 1; round `r` finds the largest packed value strictly smaller than the winner of round `r - 1`. Each round is a grid-wide maximum (a warp reduction and one `atomicMax` per warp). Ties are broken by index automatically because packed values are distinct.

### Implementation
```include cuda/naive.cu
```

### Complexity
- `k` full passes over the input: traffic `4 * N * k` bytes, so for `k = 64` that is 64 times more than necessary.
- Simple and correct, but it only wins for tiny `k`.

## Approach 2: Radix select + gather + small sort
### Intuition
1. Map each float to a 32-bit key whose unsigned order equals the float order (flip all bits for negative numbers, just the sign bit for non-negative ones).
2. **Four rounds**, from the most significant byte: build a 256-bin histogram of that byte over the elements whose higher bytes equal the bytes decided so far. A single thread then walks the histogram from the top bin down until the cumulative count reaches `k_rem`: that bin holds the threshold's byte; the elements in the bins above it are all winners, which reduces `k_rem`. After four rounds the full threshold key `T` is known, plus how many elements equal to `T` are needed.
3. **One gather pass** writes every element with key `> T`, plus the first `k_rem` elements with key `== T`, into a candidate list of exactly `k` entries. Which of several equal elements are taken depends on the order of the atomics, which is why the problem accepts any consistent set of indices.
4. **One block** sorts the `k <= 64` candidates (a bitonic network in shared memory) and writes `values` and `indices`.

The histogram kernel uses `__match_any_sync` so lanes that hit the same bin first merge their counts: without it, the first round (where most floats share a few exponent bytes) would serialize shared-memory atomics.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Five passes over the input (four histograms and the gather): traffic `5 * 4 * N` bytes, independent of `k`; the sort touches only 64 elements.
- Work is O(N) with a small constant. The cost does not depend on the data distribution (sorted, reversed, all-equal): that is the advantage of selecting by value bits instead of by comparisons.

## Performance on your GPU
```perf-table
```
The benchmark input is 128 MB. The radix-select version takes about 1.06 ms. The reported "GB/s" counts a single pass (4 bytes per element), so the five real passes correspond to roughly 600 GB/s of actual traffic, close to the DRAM peak. The naive version takes about 13.8 ms (13x slower): 64 passes at similar speed.

## Common mistakes
- **Treating floats as integers directly**: negative floats compare in reverse order as raw bit patterns. Without the key transform the answer is wrong for inputs with negative numbers (*Wrong Answer*; the "all values negative" test targets this).
- **Not limiting the number of elements equal to the threshold**: taking all of them overflows the candidate list when the data has many duplicates (the "7 distinct values" test): memcheck reports it or the output is wrong.
- **Reporting the same index twice** for tied values, or an index whose value differs from `values[i]`: *Wrong Answer* from the custom checker on `indices`.
- **Returning the values unsorted**: the checker requires descending order (*Wrong Answer*).
- **Forgetting that the outputs are uninitialized**: if `k` is smaller than you assumed and some slots are never written, their garbage shows up as a wrong value.
- **Shifting a 32-bit value by 32** (the first round has no already-decided bits): undefined behaviour in C++; use a 64-bit shift or handle the first round separately.

## Going further
CUB's `DeviceSelect` and PyTorch's `topk` use the same radix-select idea for large `k`; for tiny `k` implementations switch to per-thread priority queues or bitonic top-k in registers. The same building blocks also give you sampling (top-p needs a sorted prefix of the probabilities) and the Mixture-of-Experts routers that pick the top 2 of 64 experts per token. See the related problems argmax, radix sort and top-p sampling.
