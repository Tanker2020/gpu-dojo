## Overview
Convolution is the first problem with real data reuse: every input element is used by up to `K` outputs and every filter tap by all of them. The arithmetic is `2 * K` FLOP per output while the unique data is 4 bytes in and 4 bytes out, so for large `K` the kernel is limited by on-chip traffic, not DRAM. Staging data in shared memory and reusing it from registers is the whole story ([Puzzle 11](#/puzzles/p11_conv1d)).

## Approach 1: Straight from global memory
### Intuition
One thread per output; each loops over `j`, reading `input[i + j]` and `kernel[j]` from global memory. On this GPU the L1 caches the overlapping windows well and the kernel taps are broadcast, so it is not catastrophically slow, but every FMA costs two load instructions.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `2 * K * (N - K + 1)` FLOP; load instructions: `2 * K` per output. Load/store units, not the FMA units, set the speed.

## Approach 2: Shared memory and register blocking
### Intuition
A block produces 512 consecutive outputs. It stages the filter (`K` floats) and the input slice (`512 + K - 1` floats) in shared memory once, then each of its 128 threads computes 4 neighbouring outputs: per tap, one shared read of the filter (a broadcast) and 4 FMAs on values from `sx[t0 + r + j]`, where neighbouring `r` reuse nearly the same inputs. This cuts load instructions per FMA from 2 to about 1.25.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same FLOP; global traffic `8 * N` bytes; shared memory `(2K + 511) * 4` bytes per block (at most about 18.5 KB for `K = 2047`).
- Each thread's four accumulators and the `fmaf` chain give instruction-level parallelism.

## Performance on your GPU
```perf-table
```
N = 16,000,000, K = 255: 8.2 GFLOP. Measured: the shared-memory kernel takes 1.043 ms (about 7.8 TFLOP/s, 18% of the FP32 peak) and the global-memory kernel 3.145 ms, 3.0x slower. Both are compute/LSU-bound, not DRAM-bound (128 MB of traffic would take 0.2 ms).

## Common mistakes
- **Flipping the kernel** (true convolution, `kernel[K-1-j]`): *Wrong Answer*; this problem is defined without a flip.
- **Computing `N` outputs** instead of `N - K + 1`: reads past the end of `input`. *Memory Error*.
- **Forgetting the halo** in the shared tile (`K - 1` extra elements): the last threads of every block read wrong data. *Wrong Answer*.
- **Missing `__syncthreads()`** after staging: *Race Detected* (racecheck) or flaky *Wrong Answer*.
- **Dynamic shared memory size** that omits the filter or the halo: out-of-bounds shared access, *Memory Error*.

## Going further
Production 1D convolutions (audio, depthwise convs) use the same tiling, often with the filter in constant memory when it is small, and switch to FFT-based convolution for very large `K` (cost `N log N` instead of `N K`). Multi-channel convolution reformulates as a GEMM (im2col) to use tensor cores. See Conv2D and Gaussian Blur.
