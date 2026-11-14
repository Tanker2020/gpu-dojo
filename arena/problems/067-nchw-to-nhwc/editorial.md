## Overview
Frameworks store image tensors as NCHW (all of channel 0, then all of channel 1, ...), while tensor-core convolutions and most image libraries want NHWC (all channels of pixel 0, then pixel 1, ...). Converting between them moves every element once and computes nothing, so the kernel is a pure **memory-access-pattern** exercise. Per image it is exactly a **matrix transpose**: view the NCHW image as a `C × (H·W)` matrix and produce the `(H·W) × C` matrix. A thread-per-element kernel can make either its reads or its writes coalesced, never both; the standard cure is to stage a tile in shared memory (the "corner turn"), exactly as in [Matrix Transpose](#/arena/matrix-transpose).

Useful earlier puzzle: [Puzzle 20](#/puzzles/p20_transpose).

## Approach 1: one thread per input element
### Intuition
Thread `i` reads `in[i]` (consecutive threads read consecutive addresses) and writes it to its NHWC position. The reads are perfect; the writes are not.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N·C·H·W)` work, 8 bytes per element in the ideal case. Neighbouring threads (consecutive pixels) write `C` floats apart: with `C = 64` the 32 stores of a warp land in 32 different 32-byte sectors, and each sector is only partly used per store. It runs at 210 GB/s instead of 620 GB/s.

## Approach 2: one thread per output element
### Intuition
Do it the other way round: thread `i` computes where its output element comes from, so the stores are coalesced, and the loads are strided by `H·W`.

### Implementation
```include cuda/alt_flat_output.cu
```

### Complexity
Same work. Now 32 consecutive threads write 32 consecutive floats, but their loads come from 32 different channels, `H·W` floats apart. On this GPU that is already good (the large L1/L2 caches absorb it): within 3% of the best kernel for `C = 64`, but 40% slower for `C = 512` with 256-pixel images, where the strided reads touch too many distinct cache lines at once.

## Approach 3: shared-memory tile, plus a small-C path (the solution)
### Intuition
For `C ≥ 16`: a block takes a 32 (pixels) × 32 (channels) tile of one image. Phase 1 reads the tile from `in` with consecutive threads on consecutive pixels (coalesced) into a shared array; phase 2 writes it to `out` with consecutive threads on consecutive channels (coalesced), reading the shared array transposed. The array is declared `[32][33]`: the extra column makes the transposed read conflict-free (without padding all 32 lanes would hit the same shared-memory bank; the code is still correct, only slower, and the verdict is *Accepted* either way). Image `n` is the third grid dimension, so a tile never straddles two images.

For `C < 16` (RGB, RGBA) a 32 × 32 tile would use 3 of 32 columns. There the best kernel is the simple "thread per output element" one: its `C` input streams are each read sequentially and the caches absorb them.

### Implementation
```include cuda/solution.cu
```

### Complexity
`O(N·C·H·W)` work and the minimum 8 bytes of DRAM traffic per element; all global accesses are coalesced.

## Performance on your GPU
```perf-table
```
(32, 64, 128, 128): the tile kernel takes 0.435 ms (617 GB/s, 92% of peak), the output-indexed kernel 0.448 ms, the input-indexed naive kernel 1.274 ms (2.9 times slower). (256, 512, 16, 16): 0.431 ms, 0.602 ms (1.4 times) and 1.275 ms. (8, 3, 1024, 1024), RGB: 0.341, 0.324 and 0.325 ms: all three are at the memory limit, since with `C = 3` the writes are contiguous in groups of 12 bytes. The lesson of this benchmark set is that the right mapping depends on `C`.

## Common mistakes
- **No bounds checks** on the tile: `C` or `H·W` not a multiple of 32. A missing load guard reads outside the array (*Memory Error*, even though every output was right); a missing store guard writes outside (*Wrong Answer*, reported by the out-of-bounds canary).
- **Forgetting to transpose the tile** (reading `t[j][tx]` instead of `t[tx][j]`): the layout is not converted. *Wrong Answer*.
- **Missing `__syncthreads()`** between filling and reading the tile: *Wrong Answer* on the first test large enough to span several warps (the 7 × 100 × 527 test).
- **Image offset by `H·W` instead of `C·H·W`** (or the wrong stride for `out`): works for `N = 1`, fails once there are two images. *Wrong Answer* (example 2 is `N = 2`).
- **Rounding the grid down** (`HW / 32` tiles): partial tiles are never launched; for `HW < 32` the grid is empty. *Runtime Error* (invalid launch configuration).
- **No padding in the shared tile** is not a verdict: it only costs bank conflicts (I tried it: Accepted).

## Going further
cuDNN and cuBLAS avoid the conversion by providing kernels for both layouts, and inside a network the layout is converted once at the input; when conversion is unavoidable it is fused into the neighbouring kernel (a convolution that reads NCHW and writes NHWC). The same corner-turn appears in 2D FFTs, in the transposes of attention heads (`[B, S, H, D]` ↔ `[B, H, S, D]`) and in [Matrix Transpose](#/arena/matrix-transpose).
