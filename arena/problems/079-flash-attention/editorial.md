## Overview
FlashAttention is not a different formula; it is a different **order of computation** for `softmax(Q Kᵀ / √d) V` that never writes the `S × S` score matrix to memory. For this problem that is not just an optimization: the largest test has `S = 65,536`, where the matrix would take 16 GiB and this GPU has 15.6 GiB, so a solution that stores it fails with a CUDA error. The ingredients are:

- **Tiling over keys.** A block owns a tile of query rows and streams the keys and values through shared memory in tiles.
- **Online softmax.** For every query row keep a running maximum `m`, a running sum `l = Σ exp(s − m)` and an output accumulator. A new key tile may raise the maximum; then `l` and the accumulator, which were computed relative to the old maximum, are multiplied by `exp(m_old − m_new)`. At the end `output = acc / l` and `lse = m + ln l`.
- **The log-sum-exp output.** FlashAttention also returns `lse[i] = ln Σ_j exp(s_ij)`, the one number per row that the backward pass needs to recompute the probabilities without storing them. It falls out of the same running values for free; the mistake to avoid is the base of the logarithm (kernels that use `exp2` work in base 2 internally, so convert with `ln 2`).
- **`causal`** switches the lower-triangular mask on: the loop bound of a block stops at its last row, and only the diagonal tile needs the per-element comparison.

It builds on the tiled multiplication of [Puzzle 16](#/puzzles/p16_matmul_tiled) and the stable softmax of [Puzzle 22](#/puzzles/p22_softmax). The simpler single-head version of the same idea is [softmax attention](#/arena/softmax-attention), and the masks are explained in [causal attention](#/arena/causal-attention).

## Approach 1: Materialize the scores, but in chunks
### Intuition
The textbook pipeline (scores, softmax, weighted sum) needs `S²` floats. A "memory-safe" version processes a *chunk* of query rows at a time, so the scratch matrix is `chunk × S` (256 MB here) instead of `S × S`. It is correct for every size and passes all tests, including `S = 65,536`, but every chunk still writes its scores to global memory and reads them back twice.

### Implementation
```include cuda/naive.cu
```

### Complexity
- FLOPs: `4 S² d` (twice as many as needed when `causal = 1`, since the masked half is computed anyway).
- Traffic: `3 × 4 S²` bytes through the scratch matrix. For `S = 16,384` that is 3.2 GB, 5 ms at DRAM speed even if every access were perfect; the simple thread mappings (a thread per score reading `K` with stride 64, a thread per row for the softmax) make it far worse. Profile of the non-causal benchmark per chunk of 4096 rows: scores 13.4 ms, softmax 6.9 ms, weighted sum 3.2 ms.
- A solution that allocates all `S × S` floats works while the matrix fits in GPU memory and fails on the `S = 65,536` test (measured: *Runtime Error*, 14 of 15 tests passed): the point of the memory rule.

## Approach 2: Register-tiled FlashAttention (d = 64)
### Intuition
Because `d = 64` is a compile-time constant, a block can own 64 query rows and each thread can own a **4 × 4 patch** of the score tile and, later, a 4 × 4 patch of the output tile. A 16 × 16 arrangement of 256 threads covers the 64 × 64 tile. The inner loops then look like a register-blocked matrix multiplication:

- **Scores** `S = Q Kᵀ`: for each `k` in `0..63` a thread loads 4 query values and 4 key values (one 128-bit shared-memory load each, from tiles stored *transposed*: `Qᵀ[k][row]`, `Kᵀ[k][key]`) and does 16 FMAs. That is 16 FMAs per 2 loads, instead of 1 FMA per load for a thread that computes one score.
- **Statistics:** the 16 threads of one row group are 16 adjacent lanes, so the row maximum is a 4-step `__shfl_xor_sync`. The running sum is kept as a **per-thread partial** and only reduced across the 16 lanes once, at the very end.
- **P V:** the exponentials are written back to shared memory (re-using the space of the `K` tile, since the scores are in registers now) as `Pᵀ[key][row]`, and the output patch accumulates `acc[i][c] += P[i][j] · V[j][c]` with the same 16 FMAs per 2 loads.
- **Occupancy:** 48 KB of shared memory and `__launch_bounds__(256, 2)` allow two blocks per SM.
- **Causal:** blocks are scheduled longest-first, the key loop of a block stops at its last row, and a row that has seen no visible key yet is guarded against `−∞ − (−∞) = NaN`.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same `4 S² d` FLOPs (half with `causal = 1`), but global traffic is only `Q`, `K`, `V`, the output and the re-reads of `K`/`V` (a block re-reads all keys and values once; 64 query rows per block means `S/64` passes over `K`, `V` served mostly from the L2 cache).
- Scratch memory: none.

There is a third version in the Solutions tab, `alt_simple_online.cu`: the same online softmax with 32 query rows per block and one or two scores per thread (no register tiling). It never stores the matrix and passes every test, but it is about 4 times slower than the register-tiled kernel.

## Performance on your GPU
```perf-table
```
For `S = 16,384`, `d = 64` the register-tiled kernel takes **4.33 ms non-causal (15.9 TFLOP/s)** and **2.25 ms causal** (15.3 TFLOP/s on the useful half), about 36% of this GPU's FP32 peak (44 TFLOP/s), and for the `S = 65,536` test 66 ms (16.5 TFLOP/s): the throughput does not degrade with length, because there is no S-dependent memory. The simple online kernel takes 17.4 ms and 9.7 ms (3.9 TFLOP/s), the chunked three-kernel version 93.7 ms and 86.3 ms (0.7 TFLOP/s; 22× and 38× slower than the reference). The causal variant of the chunked version is barely faster than the non-causal one, because it still computes and writes the whole matrix. The remaining gap to the peak is shared-memory bandwidth and the exponential/synchronization work between the two matrix products; production kernels close it with tensor cores and asynchronous copies.

## Common mistakes
- **`lse` in the wrong base or without the maximum**: kernels that work with `exp2` hold the maximum in base 2; forgetting the `ln 2` conversion gives `lse = 2.69` instead of `1.86` (*Wrong Answer* on Example 1). Using `log2` instead of `log` in the three-kernel version is the same bug. Not writing `lse` at all leaves the harness's fill pattern (*Wrong Answer*).
- **Ignoring `causal`**: row 0 would average over all keys (expected 10, got 15 on Example 2). **Excluding the diagonal** (`j < i`): row 0 sees nothing, the sum is 0, the result `nan` (*Wrong Answer*).
- **No max subtraction** (`exp` of scores around 100): `nan` (*Wrong Answer*). **Not rescaling the accumulator** when the maximum grows: a few percent error that only appears with more than one key tile, so it first fails at `S = 65`. **Keys past `S` in the last tile treated as visible** (zero rows score 0 and still get weight): *Wrong Answer*, even on the 3-key example.
- **Missing barrier before the `K` tile is overwritten by `Pᵀ`**: every output was right in all 15 tests, and the sanitizer flagged *Race Detected*.
- **Materializing all `S × S` scores**: every test up to `S = 16,384` passes, then *Runtime Error* on the 65,536 test (cudaMalloc fails and the kernels receive a null pointer). The chunked version above is the legal way to stay with the simple algorithm.

## Going further
The original FlashAttention paper (Dao et al., 2022) derives this algorithm and its I/O complexity; FlashAttention-2 reorders the loops so that each warp owns rows and the rescaling is rarer, and FlashAttention-3 uses Hopper's asynchronous tensor-core and TMA instructions. The saved `lse` is what the attention-backward problem later in the bank uses to recompute `P` tile by tile instead of storing it. For very long sequences with one query (decoding) the key range must be split over blocks and merged, as in the [grouped-query attention](#/arena/grouped-query-attention) problem.
