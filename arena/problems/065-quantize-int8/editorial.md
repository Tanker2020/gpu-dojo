## Overview
Symmetric int8 quantization maps a row of floats onto the integers −127…127 by dividing by one number, the row's **scale** `absmax / 127`. In LLM inference this shrinks activations and weights to a quarter of their size, so that the next matrix multiply can run on int8 tensor cores. The kernel has two phases per row: a **reduction** (the absolute maximum) and an **elementwise pass** that needs the result of the reduction. The arithmetic is trivial; the cost is in reading each row twice and writing one byte per value, so the kernel is memory-bound and the whole game is the memory access pattern.

Two details decide correctness. **Rounding:** the specification is round half to even (`rintf`, the IEEE default), which differs from `roundf` (half away from zero) exactly on the values `k + 0.5`, and a row of integers scaled by a power of two creates such values on purpose. **Zero rows:** a row of zeros has scale 0; the code must produce zeros instead of dividing by it.

Useful earlier puzzles: [Puzzle 14](#/puzzles/p14_row_sum) (a reduction per row) and [Puzzle 17](#/puzzles/p17_warp_sum) (warp shuffles).

## Approach 1: one thread per row
### Intuition
Rows are independent, so give each row to a thread: scan for the maximum, compute the scale, scan again and quantize. No synchronization at all.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(M·N)` work, `5` bytes of DRAM traffic per element in the ideal case (read 4, write 1). But a warp's 32 threads read 32 different rows, `N` floats apart, so each load instruction touches 32 cache lines, and the combined rows of a block (`128 · 16 KB`) do not fit in the L1 cache, so the second pass reads DRAM again. Only `M` threads exist (16,384 here, a fraction of what the GPU can hold). Result: `8×` slower than the solution.

## Approach 2: one block per row (the solution)
### Intuition
Let a whole block cooperate on a row. The threads stride over the row so that consecutive threads read consecutive addresses (coalesced). Each thread keeps a running maximum; a warp-shuffle butterfly (`__shfl_xor_sync`) combines the 32 lanes, a tiny shared array combines the 8 warps, and the scale is broadcast through shared memory. The second pass re-reads the row (a 16 KB row is still in the L1/L2 cache) and writes the int8 values. When `N` is a multiple of 4 the loads are `float4` and four results are packed into one 32-bit store; otherwise the same loops run with scalar accesses.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(M·N)` work, DRAM traffic `5` bytes per element (the second read comes from cache). The reduction is `O(N/256 + log 256)` steps per row. Each value is divided by the scale (`x / s`, correctly rounded) rather than multiplied by a precomputed reciprocal, so that exact ties such as `2.5 / 1 = 2.5` stay exact.

### Variant: scalar accesses only
```include cuda/alt_scalar_block.cu
```
The same structure without `float4` loads and without packed stores. On this GPU it is as fast as the vectorized kernel (0.54 ms against 0.54 ms on 16384 × 4096, and 0.68 ms against 0.75 ms on 2048 × 32768): the memory system already coalesces the byte stores of a warp into full sectors. The vector path is kept in the reference only because it does no harm.

## Performance on your GPU
```perf-table
```
16384 × 4096 (67 M values, 335 MB moved): the block-per-row kernel takes 0.538 ms, i.e. 624 GB/s counted at 5 bytes per element (93% of the 672 GB/s DRAM peak). The thread-per-row version needs 4.02 ms (7.4 times slower). On 2048 × 32768 (long rows) the solution takes 0.749 ms and the naive kernel 6.91 ms (9.2 times). The long rows are slightly slower for the block kernel because a 128 KB row is no longer certain to stay in L1 between the two passes.

## Common mistakes
- **`roundf` or a truncating cast instead of `rintf`.** `roundf(2.5) = 3` but the specification says 2. The first example already contains `0.5, 1.5, 2.5`; the tie test (`x/scale` exactly `k + 0.5` for 64 rows) repeats it at scale. A truncating `(int)` cast and `floorf` fail the same example. *Wrong Answer* (observed for all three).
- **Signed maximum instead of the maximum of absolute values**, so that an all-negative row gets scale 0 or a tiny scale: *Wrong Answer* on the very first example.
- **Dividing by 128 instead of 127**, or computing the scale per matrix instead of per row: *Wrong Answer* (the scale output differs).
- **Missing `__syncthreads()` between the reduction and the use of the broadcast scale**: threads of warps 1…7 read a stale `s_scale`. *Wrong Answer*, data dependent (it first showed up on the 33 × 65 test).
- **Loading `float4` when `N` is not a multiple of 4**: row `r` starts at `X + r·N`, which is only 16-byte aligned when `N % 4 == 0`. A condition such as `N % 2 == 0` works for the odd-`N` tests and then faults on `N ≡ 2 (mod 4)`. *Runtime Error* (misaligned address); the 400 × 1002 test exists for this.
- **Dropping the tail** of a row when packing four values per store: *Wrong Answer*.
- **Dividing by a zero scale**: a row of zeros then produces NaN before the cast. On this GPU `(int)NaN` happens to be 0, so the result looks right by luck (I tried it: Accepted). Do not rely on it.

## Going further
Real quantization kernels fuse this step into the previous layer's epilogue (the absmax is a by-product of the activation that was just computed), use per-token scales for activations and per-channel scales for weights, and add a zero point for asymmetric schemes. FP8 and int4 formats use groups of 32 or 128 values with one scale each, which turns the row reduction into many small reductions (see [Dequantize INT4](#/arena/dequantize-int4)). The same two-phase pattern (reduce, then apply) is [RMS Norm](#/arena/rms-norm) and [Softmax](#/arena/softmax).
