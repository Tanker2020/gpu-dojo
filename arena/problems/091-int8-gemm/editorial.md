## Overview
Quantized inference stores weights and activations as 8-bit integers: a quarter of the memory of float, and hardware that multiplies them far faster than float. The matrix product `C = A · B` is computed *exactly* in integers: every product `a * b` of two int8 values is at most `(-128) * (-128) = 16,384`, and the sums are accumulated in 32 bits (they can reach `8192 * 16384 = 2^27`). Because the result is an exact integer, the judge compares bit for bit: there is no tolerance to hide behind, and the failure modes are precise ones: a too-narrow accumulator, a signed/unsigned mix-up, a misread tail.

The compute-bound story is that of [GEMM](#/arena/gemm) and [FP16 matmul](#/arena/matmul-fp16): tile for reuse, then use the hardware that is built for it. This GPU has three ways to multiply int8 values:
- ordinary integer cores, one `int` multiply-add per instruction per lane (the naive kernel);
- the `__dp4a` instruction on the ordinary cores: four int8 multiply-adds in one instruction (4x the arithmetic per instruction);
- the **tensor cores**: a warp multiplies a 16 x 16 tile by a 16 x 16 tile and accumulates in int32 in one operation (the WMMA API with `signed char` fragments).

## Approach 1: one thread per output element
### Intuition
Thread `(i, j)` runs the whole `k` loop, loading one byte of `A` and one byte of `B` per multiply-add and accumulating in an `int`.

### Implementation
```include cuda/naive.cu
```

### Complexity
`2MNK` operations and two byte loads per multiply-add: 51 ms for 4096^3, 2.7 Tops/s (tera-operations per second), about 2% of what the tensor cores deliver here. It is limited by load instructions and cache throughput, not by arithmetic: bytes are loaded one at a time, and `B[k][j]` for consecutive `k` is `N` bytes apart.

## Approach 2: shared-memory tiles with `__dp4a`
### Intuition
`__dp4a(a, b, c)` treats the 32-bit words `a` and `b` as four packed signed bytes each and returns `c + a0*b0 + a1*b1 + a2*b2 + a3*b3`. A row of `A` is contiguous along `k`, so four consecutive `k` values are one aligned word (when `K % 4 == 0`); a column of `B` is `N` bytes apart in memory, so the tile of `B` is **transposed and packed** while it is staged in shared memory (`Bs[n][k / 4]`). Each thread keeps a 4 x 4 patch of `C` in registers, as in a register-blocked SGEMM, so each pair of loaded words feeds 16 dp4a. The signed overload is the one to use: `__dp4a(int, int, int)`; the unsigned one reads `-1` as `255`.

### Implementation
```include cuda/alt_dp4a.cu
```

### Complexity
Same arithmetic, a quarter of the multiply instructions, and global traffic cut by the tile size: 4.3 ms for 4096^3 (32 Tops/s), 12x faster than the naive kernel. The remaining limit is instruction issue: packing `B` with four byte loads per word costs almost as much as the dp4a it enables.

## Approach 3: tensor cores (WMMA, int8)
### Intuition
`wmma::fragment<matrix_a, 16, 16, 16, signed char, row_major>` and its `matrix_b` twin hold 16 x 16 int8 tiles; `mma_sync` multiplies two of them and adds into an `int` accumulator fragment. The structure is the one of the half-precision tensor-core kernel: a block computes a 128 x 128 tile of `C`, staging 128 x 64 and 64 x 128 tiles of `A` and `B` in shared memory; the 8 warps are arranged 2 x 4, each owning 64 x 32 of the tile = 4 x 2 accumulator fragments, so every fragment loaded from shared memory feeds 2 to 4 MMAs.

The new problem is **alignment**. `load_matrix_sync` needs a 32-byte aligned pointer, and a 16 x 16 int8 tile has only 16 bytes per row, so a plain row-major shared tile (row stride 64 or 144 bytes) puts the second k-fragment of a row at a 16-byte offset. The solution stores both tiles in **chunked form**: `As[kc][m][16]` keeps the 16 consecutive k-values of row `m` together, `Bs[nc][k][16]` the 16 consecutive n-values of row `k`. A 16 x 16 fragment is then 256 contiguous bytes with `ldm = 16`, aligned by construction, and the copy from global memory is a straight 16-byte vector copy of each chunk. When a row length is not a multiple of 16 (`K` or `N`), the chunk is assembled byte by byte with zero fill (zeros add nothing to a dot product); this also takes care of the tails when `K`, `M` or `N` are not multiples of the tile sizes. The epilogue stores each int fragment through a per-warp shared staging area, so that stores can be bounds-checked.

### Implementation
```include cuda/solution.cu
```

### Complexity
Same `2MNK` operations; 1.05 ms for 4096^3, which is **131 Tops/s** of exact int8 arithmetic, 4x faster than dp4a and 48x faster than the naive kernel; for the 4096 x 2048 x 1001 problem it reaches 74 Tops/s (the problem is a quarter of the size, so 512 blocks make fewer than 8 waves on 66 SMs, and the tail wave is a visible share). This is a simple kernel (no software pipelining, 16 KB of shared memory, one block per SM resident at a time per 8 warps); the hardware's int8 peak is higher, and getting closer to it takes the techniques of [Tensor-Core GEMM](#/arena/tensor-core-gemm): `ldmatrix`, `mma.sync` and a `cp.async` pipeline.

## Performance on your GPU
```perf-table
```
The "GFLOP/s" column counts `2MNK` integer operations (multiply and add) per second. The three approaches are separated by factors of 12 and 4: instruction count (dp4a), then the fixed-function matrix unit (WMMA).

## Common mistakes
- **A 16-bit accumulator** (`short`, or `__half` arithmetic): `(-128) * (-128) * 2 = 32768` already overflows. Wrong Answer on Example 2 (1 of 21 tests pass).
- **A float accumulator**: every product is an exact integer in float, and sums are exact until they pass `2^24 = 16,777,216`, so all the small tests, and even the `-128` tests (their sums are multiples of 16,384), pass. The test with all `-127` and `K = 2049` has odd products and sums beyond `2^24` and fails (15 of 21 pass). A tolerance would hide this; the exact comparison does not.
- **Reading the bytes as unsigned** (`(unsigned char)`, `uint8_t` or the unsigned `__dp4a` overload): `-1` becomes `255`. Wrong Answer on Example 1 (0 of 21).
- **dp4a packing the two operands in different byte orders**, or shifting bytes into a word wrongly: Wrong Answer on Example 1. Packing `B` is where it usually goes wrong, because `B` is read along a column.
- **Tails**: a `k` loop that stops one tile early (Wrong Answer on the first test whose `K` is a multiple of the tile: 13 of 21 pass), tiles loaded without zero fill or guard when `K`, `M` or `N` are not multiples of the tile (the out-of-range bytes belong to the next row or beyond the allocation; the multiplied garbage may or may not change the answer, and **the outputs were right (21 of 21 tests pass) but the verdict was Memory Error** because the read is out of bounds), and **missing bounds checks on the stores** (writes past `C`: Wrong Answer or Memory Error).
- **16-byte vector loads when only `K % 4 == 0`** (the row start is then not 16-byte aligned): a misaligned-address Runtime Error on the first test with a ragged row (4 of 21 pass).
- **Wrong fragment pointer** (the `k` or `n` offset into the chunked tile missing): Wrong Answer from the first test with more than one k fragment (6 of 21).
- **Missing the second `__syncthreads()`** of the k loop (a fast warp refills the tile that a slow one is still reading): in this run only the largest test failed (18 of 21), because with 64 k-iterations the warps drift apart far enough; the same kernel would be flagged by racecheck. A race's verdict depends on timing and need not be the same on another run or another GPU.

## Going further
- The tensor-core instructions below WMMA (`mma.sync.m16n8k32` for int8), `ldmatrix` and a multi-stage `cp.async` pipeline are what [Tensor-Core GEMM](#/arena/tensor-core-gemm) builds; the same data path with `int8` is how cuBLASLt and CUTLASS reach the peak.
- Real quantized GEMMs add a **requantization epilogue**: multiply the int32 result by per-row/per-column scales, add a bias, round and clamp back to int8 for the next layer (compare [Quantize to int8](#/arena/quantize-int8)). The int32 product in this problem is the part that must be exact; the epilogue is cheap in comparison.
- int4, fp8 and block-scaled formats (MX) keep halving the bytes per weight. The weight-only variants (int4 weights, fp16 activations) dequantize in registers inside the same tiled loop ([Dequantize int4](#/arena/dequantize-int4)).
