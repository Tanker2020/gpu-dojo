## Overview
Every output element depends on exactly one element of each input, so the problem is *embarrassingly parallel*: assign one thread per element. This is the pattern from [Puzzle 2](#/puzzles/p02_zip) and [Puzzle 6](#/puzzles/p06_blocks) with a real launch configuration. The only things to get right are the global index, the bounds guard for the last (partial) block, and the grid size.

## Approach 1: One thread per element
### Intuition
Thread `i = blockIdx.x * blockDim.x + threadIdx.x` reads `A[i]` and `B[i]` and writes `C[i]`. Launch `ceil(N / threads)` blocks. Threads of the last block can have `i >= N`, so the work is guarded with `if (i < N)`.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` additions. Span: O(1), all threads are independent.
- Memory traffic: `12 * N` bytes (two 4-byte loads and one 4-byte store per element), so the arithmetic intensity is `1 / 12` FLOP per byte. That is far below the GPU's balance point (about 60 FLOP per byte on this card), so the kernel is *memory-bound*: its speed is the DRAM bandwidth.
- Consecutive threads access consecutive addresses, so loads and stores are fully coalesced.

## Approach 2: Grid-stride loop
### Intuition
Launch a bounded grid and let each thread loop `i += gridDim.x * blockDim.x`. The memory access pattern is identical; the benefit is amortizing launch/index setup and making the kernel independent of `N`. For a kernel this simple, it makes no measurable difference on this GPU.

### Implementation
```include cuda/alt_grid_stride.cu
```

## Performance on your GPU
```perf-table
```
A 25,000,000-element problem moves 300 MB. The RTX 4070 Ti SUPER peaks around 672 GB/s of DRAM bandwidth, which is the ceiling for any implementation: both approaches should land close to it. On this card the one-thread-per-element kernel measures about 0.49 ms (roughly 616 GB/s, 92% of peak) and the grid-stride version 0.50 ms (602 GB/s): no meaningful difference. If yours is far from it, look at the access pattern, not the arithmetic.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `C`. The harness's canary zones catch this as *Wrong Answer*, and memcheck reports it as a *Memory Error* when the output happens to be right.
- **Off-by-one guard** (`i <= N`): reads `A[N]` and `B[N]`, one past the end. The values written to `C[0..N-1]` are right, but memcheck reports an invalid global read: *Memory Error*.
- **Wrong block count** (`N / threads` with truncating division): the tail of the array is never processed, giving *Wrong Answer* whenever `N` is not a multiple of the block size.
- **Forgetting that `int` overflows**: `blockIdx.x * blockDim.x` is fine for N ≤ 100M, but code that multiplies by a larger factor can overflow 32 bits.

## Going further
Vector addition is the first benchmark of every GPU: compare your achieved GB/s with the device's peak bandwidth to see how much of the hardware you are using. Libraries (Thrust's `transform`, CUB device primitives) generate essentially this kernel; fusing the add with neighbouring elementwise operations (so `C` never travels to DRAM and back) is where real speedups come from. See also SAXPY and matrix addition.
