## Overview
Adding `N` numbers is *memory-bound*: the arithmetic is trivial and the speed limit is how fast you can stream the array from DRAM. The challenge is purely structural. One thread block cannot saturate the GPU, and blocks cannot synchronize inside a kernel, so the reduction must be *hierarchical*: each thread accumulates many elements, each block combines its threads, and the per-block results are combined afterwards. This is the pattern from [Puzzle 10](#/puzzles/p10_dot_product) and [Puzzle 18](#/puzzles/p18_reduce_sum) at full scale.

## Approach 1: A single block
### Intuition
Launch one block of 1024 threads. Thread `t` sums elements `t, t + 1024, t + 2048, ...`, the block reduces the 1024 partial sums in shared memory with a tree, and thread 0 writes the result. No inter-block communication is needed, so it is the easiest correct solution.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work: `N` additions. Memory traffic: `4 * N` bytes, the minimum possible.
- But a block runs on exactly one of the 66 SMs, and one SM can only keep so many loads in flight. The kernel uses a small fraction of the available bandwidth, however many elements there are.

## Approach 2: Two kernels with a scratch buffer
### Intuition
1. **Per-thread:** a grid-stride loop (about 1024 blocks of 256 threads) with `float4` loads: each thread streams 16 bytes at a time, which gives the memory system enough independent requests in flight to reach near-peak bandwidth.
2. **Per-warp:** reduce the 32 lane sums with `__shfl_down_sync` (no shared memory, no barriers).
3. **Per-block:** lane 0 of every warp writes its sum to an 8-entry shared array; after one `__syncthreads()`, the first warp reduces those 8 values and thread 0 stores the block's partial sum to a scratch buffer.
4. **Final:** a second kernel with a single block adds the at most 1024 partial sums and writes `output[0]`.

The scratch buffer is allocated once (`static`) and reused: `cudaMalloc` is slow and implicitly synchronizes, so allocating on every call would cost more than the reduction itself.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Work `N`, span O(N / (blocks * threads) + log(block size)), traffic `4 * N + 4 * blocks` bytes: essentially one pass over the input.
- Arithmetic intensity is `1 / 4` FLOP per byte, firmly memory-bound.

## Approach 3: One kernel and an atomic per block
### Intuition
Instead of a scratch buffer and a second kernel, zero the output with `cudaMemset` and let each block add its partial sum to `output[0]` with a single `atomicAdd`. Only 1024 atomics happen in total, so contention is irrelevant. The trade-off: the atomics can complete in a different order on every run, and floating-point addition is not associative, so the last bits of the result vary between runs (the tolerance of the problem is built for this).

### Implementation
```include cuda/alt_atomic.cu
```

## Performance on your GPU
```perf-table
```
The input is 160 MB (far beyond the 48 MB L2). Both multi-block versions run at about 0.25 ms, roughly 635 GB/s, i.e. 94% of the ~672 GB/s DRAM peak: there is nothing left to win. The single-block version takes about 10.3 ms (16 GB/s), 40 times slower, because one SM cannot pull data fast enough. The `cudaMemset` plus atomic version and the scratch-buffer version are indistinguishable.

## Common mistakes
- **Not writing `output` when it is garbage**: `output` is uninitialized. Accumulating with `atomicAdd` without zeroing it first gives a huge wrong sum (*Wrong Answer*).
- **No grid-stride loop** (each thread handles at most one element): fine for small tests, but the 1,000,003-element test and the benchmark lose most of the data (*Wrong Answer*).
- **A missing `__syncthreads()` in the shared-memory tree**: may still produce the right answer on small data, but racecheck reports a hazard (*Race Detected*); removing barriers between the early (multi-warp) steps usually gives wrong answers.
- **`__syncthreads()` or full-mask shuffles inside a divergent `if`**: threads that skip the barrier break the others (undefined; can hang: *Time Limit Exceeded*).
- **Allocating scratch memory on every call without freeing it**: the benchmark calls `solve` dozens of times, so the leak ends in a *Runtime Error* (out of memory), and an allocate-and-free pair per call costs more than the reduction.
- **Accumulating in a float with a single serial chain** over millions of elements loses precision: the checker's tolerance (1e-5 of the sum of magnitudes) is generous for a tree but not for a naive chain of 40 million additions.

## Going further
Real libraries (CUB's `DeviceReduce`) use exactly this structure plus tuning for each architecture, and can do the second step inside the same kernel with a "last block done" counter or cooperative groups' grid-wide sync. Look at how a deterministic (bit-reproducible) reduction differs from the atomic version, and at the max/min/argmax variants, which need the same skeleton with a different combine operator. See also dot product and mean squared error, which are this reduction fused with an elementwise map.
