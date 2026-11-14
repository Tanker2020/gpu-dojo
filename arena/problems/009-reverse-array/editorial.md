## Overview
Reversal is a pure permutation: element `i` goes to position `N-1-i`. Because the array is modified in place, you cannot simply give every element its own thread: the thread that writes position `j` must have read the old value of `j` first. The clean solution is to assign one thread to each *pair* `(i, N-1-i)` and let it swap the two values. This is [Puzzle 3](#/puzzles/p03_guards)-style bounds thinking plus the block/thread indexing of [Puzzle 6](#/puzzles/p06_blocks).

## Approach 1: Out-of-place copy, then copy back
### Intuition
The obvious way to avoid a read/write hazard is a temporary buffer: write the reversed array to scratch memory, then copy it back over `data`. It is correct and trivially parallel (every output element has its own thread), but it moves every element four times and needs `N` extra floats plus a `cudaMalloc`.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic: `16 * N` bytes (read + write to scratch, then read + write back) instead of `8 * N`, plus an allocation and a free on every call.
- Extra memory: `4 * N` bytes. For `N = 100,000,000` that is 400 MB of scratch.

## Approach 2: One thread per pair, swap in registers
### Intuition
Thread `i` with `i < N-1-i` reads `data[i]` and `data[N-1-i]` into registers, then writes them back crosswise. Each pair is owned by exactly one thread, so there is no race. For odd `N` the middle element has `i == j` and is skipped. Only `N/2` threads are needed. Both accesses are coalesced (the back half is read in descending order, which a warp still maps onto contiguous 128-byte lines).

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N/2` swaps. Traffic: `8 * N` bytes (each element read once and written once), no extra memory.
- Arithmetic intensity is zero: the kernel is purely bandwidth-bound.

## Performance on your GPU
```perf-table
```
The 25,000,000-element array is 100 MB, more than twice the 48 MB L2, and the benchmark restores the array between runs outside the timed region. Measured here: the in-place swap takes 0.302 ms (662 GB/s against a ~672 GB/s peak). The scratch-buffer version takes 2.259 ms, 7.5x slower: twice the memory traffic, and on top of that a `cudaMalloc` and a `cudaFree` in every call, which cost far more than the copies themselves. Scratch buffers inside `solve` are paid for on every invocation.

## Common mistakes
- **Launching `N` threads, each swapping** (`if (i < N)`): every pair is swapped twice and the array comes back unchanged. *Wrong Answer*.
- **Missing `i < j` / `i < N/2` guard**: for the second half `j < i`, the same bug.
- **Writing before both values are read**: `data[i] = data[j]; data[j] = data[i];` loses the old `data[i]`. *Wrong Answer*.
- **Block count based on `N` instead of `N/2`** is harmless but wastes half the threads; **block count based on `N/2` rounded down** (`(N/2)/threads`) misses the tail. *Wrong Answer* for `N` not a multiple of `2 * threads`.
- **Launching zero blocks**: for `N = 1`, `(N / 2 + threads - 1) / threads` is 0 and a launch with an empty grid fails with `invalid argument`. *Runtime Error* on the `N = 1` test. Return early when `N < 2`.

## Going further
Reversal is the simplest *in-place permutation*. In place permutations with less structure (bit reversal for FFTs, transposing a square matrix) need the same care: each element must have exactly one owner and no read-after-write hazard. `thrust::reverse` is this kernel. Reversal along a dimension of a tensor is used for backward passes of RNNs and for flipping images (see Image Flip).
