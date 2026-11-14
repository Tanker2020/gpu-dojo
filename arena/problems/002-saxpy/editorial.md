## Overview
SAXPY is vector addition with one extra multiply, so the same pattern applies: every output element depends on exactly one `x` and one `y`, hence one thread per element ([Puzzle 2](#/puzzles/p02_zip), [Puzzle 6](#/puzzles/p06_blocks)). The new idea is a *scalar kernel argument*: `a` is copied into the kernel's parameter space at launch and is available to every thread for free. The interesting question is performance: SAXPY does 2 FLOP per 12 bytes, so it measures the memory system, not the ALUs.

## Approach 1: One thread per element
### Intuition
Thread `i` loads `x[i]` and `y[i]`, computes `a * x[i] + y[i]` (the compiler emits one fused multiply-add) and stores `out[i]`. Guard with `i < N` for the partial last block.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work: `N` FMAs (2 FLOP each). Span O(1).
- Traffic: `12 * N` bytes. Arithmetic intensity `2 / 12 ≈ 0.17` FLOP per byte; this GPU needs about 60 FLOP/byte to be compute-bound, so the kernel is firmly memory-bound.
- Consecutive threads touch consecutive addresses: every warp-level access is a coalesced 128-byte transaction.

## Approach 2: Vectorized `float4` loads
### Intuition
Each thread loads and stores 16 bytes at a time. Fewer, wider memory instructions reduce instruction issue pressure and are the standard trick when a kernel is *close* to the bandwidth limit. Because `N` is rarely a multiple of 4, a small tail kernel handles the last `N % 4` elements. On this GPU, the plain kernel is already so close to the DRAM limit that there is nothing left to win.

### Implementation
```include cuda/alt_float4.cu
```

## Performance on your GPU
```perf-table
```
The 25,000,000-element benchmark moves 300 MB, far more than the 48 MB L2, so the numbers measure DRAM. Measured here: the plain kernel takes about 0.481 ms (623 GB/s, against a ~672 GB/s peak) and the `float4` version 0.485 ms (618 GB/s). Both sit within a few percent of the hardware limit, which is why this problem is not performance-graded: there is no teachable gap, a straightforward kernel is already as fast as the memory system allows.

## Common mistakes
- **Missing guard** (`if (i < N)`): threads of the last block write past the end of `out`. *Wrong Answer* (the harness's canary zone) or *Memory Error*.
- **Using `N / threads` blocks** (truncating division): the tail of the array is never processed. *Wrong Answer* whenever `N` is not a multiple of the block size.
- **Passing `a` through a device pointer** or forgetting to forward it to the kernel: the kernel computes with garbage. *Wrong Answer*.
- **`float4` without a tail**: for `N % 4 != 0` the last elements stay at the harness's fill pattern. *Wrong Answer* on the `N = 259` test.
- **Vector loads past the end**: computing `N4 = N / 4 + 1` and reading a whole `float4` for the last partial group reads out of bounds: *Memory Error*.

## Going further
SAXPY is the "hello world" of BLAS (`cublasSaxpy`). Real code rarely runs it alone: the multiply-add is fused into the producer or consumer kernel so the intermediate never goes to DRAM. See vector addition and matrix addition for the same pattern in other shapes.
