## Overview
Sorting floats looks like [radix sort](#/arena/radix-sort) with one extra step, but the step is the whole lesson: **the bit pattern of a float is not ordered like the float**. An IEEE-754 float is `sign | exponent | mantissa`. For positive numbers the bit pattern, read as an unsigned integer, increases with the value (a bigger exponent, or the same exponent with a bigger mantissa, is a bigger number). For negative numbers the sign bit makes the pattern *larger* than every positive number's, and among negatives the larger magnitude (which is the *smaller* number) has the larger pattern. So raw bits sort as: `0, 1, 2, ... (positives), then -0, then -tiny ... -huge`. Wrong twice.

The fix is a reversible bit trick: if the sign bit is set, flip **all** 32 bits; otherwise flip only the sign bit. Then `-huge < ... < -0.0 < +0.0 < ... < +huge` compares correctly as unsigned integers (denormals and infinities included, because their patterns follow the same monotone rule), and the inverse transform restores the float exactly. Everything after that is an integer sort. Ideas from earlier puzzles: scans ([Puzzle 13](#/puzzles/p13_prefix_sum_blocks)) for the ranks, and memory traffic accounting.

## Approach 1: a bitonic sorting network
### Intuition
A sorting network does the same compare-exchanges whatever the data is, which makes it trivial to parallelize: pad the array to a power of two `P` with `+inf` (padding values sort to the end, and they equal real `+inf` values, which are interchangeable), then for `k = 2, 4, ..., P` and `j = k/2, ..., 1` launch one kernel in which thread `i` compares element `i` with element `i ^ j` and swaps them if they are on the wrong side for the sequence's direction. There are `log2(P) (log2(P) + 1) / 2` such sweeps: 300 for `P = 2^24`, 325 for `2^25`.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N log^2 N)` compare-exchanges, and every sweep reads and writes the whole padded array (8 bytes per element). Measured 54 ms for `N = 2^24` and 117 ms for `N = 25,000,000` (padded to `2^25`, which costs 1.34x extra elements on top of the extra sweeps). A fully tuned bitonic sort does the sweeps with small `j` in shared memory and is several times faster, but it still makes tens of passes where a radix sort makes four.

## Approach 2: transform the floats into integer keys and radix sort
### Intuition
Use the key transform from the overview and the single-kernel-per-pass radix sort of [Problem 84](#/arena/radix-sort) (8-bit digits, 4 passes, warp-match ranking, decoupled look-back). The transform is applied when the first pass loads a key (and when the histogram kernel reads it), and its inverse when the last pass stores one, so the extra work is a couple of integer instructions per key and **no extra memory traffic**. A separate "transform the whole array, sort, transform back" would add two full passes (16 bytes per key) to a sort that moves 36.

The `-0.0` question disappears: the two zeros get adjacent keys (`-0.0` just before `+0.0`), and since the transform is a bijection the output has exactly the zeros the input had.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(4 N)` work, 36 bytes per key. Measured 1.40 ms for `N = 2^24` and 2.05 ms for `N = 25,000,000` (both about 12 Gkeys/s, with no padding penalty because nothing needs a power-of-two size), 39 and 57 times faster than the bitonic network.

## Performance on your GPU
```perf-table
```
The GB/s column counts one read and one write of the array only; a 4-pass sort really moves 4.5 times that.

## Common mistakes
- **Sorting the raw bits as unsigned integers**: Wrong Answer on Example 1 (negatives come after positives, and among negatives the order is reversed).
- **A half-right key transform**: flipping only the sign bit (so negatives are ordered by magnitude), or flipping all bits for negatives but not setting the sign bit of positives (the two groups overlap): Wrong Answer on Example 1. A wrong inverse transform, or forgetting the inverse on the last pass, is caught the same way.
- **Normalizing `-0.0` to `+0.0`** (a tempting "cleanup" before sorting): the output is sorted but no longer contains the same bit patterns. Wrong Answer, on the first test with both zeros (8 of 21 tests pass before it).
- **Bitonic padding with `FLT_MAX` instead of `+inf`**: with a `+inf` in the input the padding sorts in front of it and lands inside the output. Wrong Answer, on the test with infinities (11 of 21 pass before it).
- Bitonic network with the wrong sort direction, or a missing last stage (`j = 1`): Wrong Answer. A missing tail guard in the radix sort: Wrong Answer.

## Going further
- Fuse the transform with whatever comes before or after the sort (loading from a model's output, writing indices): it is free inside a kernel that already touches each element.
- For key-value pairs (sort indices by a float key, as in top-p sampling) carry a payload through the passes.
- NaNs are excluded here; the same transform orders them past `+inf` (positive NaNs) or before `-inf` (negative NaNs), which is how `thrust::sort` and CUB treat floats.
- When the data is already almost sorted, or only the top `k` values are needed, a different algorithm wins ([Problem 47](#/arena/top-k), [Problem 63](#/arena/merge-sorted)).
