## Overview
Colour inversion is an in-place elementwise operation on 8-bit data. Correctness is easy (each pixel is independent, no hazards); the interesting question is the *granularity*: a thread per byte moves a single byte per memory instruction, a thread per pixel moves four. This is the first problem where the data type matters for bandwidth: see [Puzzle 6](#/puzzles/p06_blocks) for the indexing.

## Approach 1: One thread per byte
### Intuition
Treat the image as `4 * H * W` independent bytes. Thread `i` loads `image[i]`; if `i % 4 != 3` it stores `255 - image[i]`, otherwise it leaves the alpha byte alone. Simple, but a warp's 32 threads access only 32 bytes, so each memory instruction uses a quarter of a 128-byte line, and the GPU needs four times as many load/store instructions (and threads) as necessary.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `8 * H * W` bytes (4 bytes loaded and 4 stored per pixel), but 4x as many memory instructions and threads as the vectorized version. Small accesses cannot keep the memory system saturated.

## Approach 2: One thread per pixel with a 4-byte access
### Intuition
Cast the buffer to `uchar4*`. Thread `i` loads the whole pixel with a single 32-bit load, negates `x`, `y`, `z`, leaves `w`, and stores the pixel with one 32-bit store. Every pixel is handled by one thread, four times fewer threads, four times fewer memory instructions, and the accesses are fully coalesced (a warp moves 128 contiguous bytes).

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same traffic, `H * W` threads instead of `4 * H * W`; the kernel is bandwidth-bound and reaches the DRAM limit.

## Performance on your GPU
```perf-table
```
The 6000 x 4000 image is 96 MB, twice the 48 MB L2, and the benchmark restores it between runs outside the timed region. Measured here: the per-pixel `uchar4` kernel takes 0.304 ms (631 GB/s against a ~672 GB/s peak) and the per-byte kernel 0.473 ms (406 GB/s), 1.6x slower.

## Common mistakes
- **Inverting alpha too**: the last byte of every pixel changes. *Wrong Answer*; the random alpha values in the tests catch it (an all-255 alpha would not).
- **Wrong skip test**: `i % 4 == 0` skips red instead of alpha. *Wrong Answer*.
- **`~p` on a whole 32-bit pixel** without masking the alpha byte: inverts alpha too. *Wrong Answer*.
- **Signed `char` arithmetic**: with `char` instead of `unsigned char`, `255 - c` can go negative. Use `uint8_t` / `uchar4`.
- **Block count from `H * W` when threads are per byte** (or the reverse): too few threads leave the tail untouched, *Wrong Answer*; too many without a guard write out of bounds, *Memory Error*.

## Going further
Image-processing kernels on 8-bit data almost always load 4 or 16 bytes at a time (`uchar4`, `uint4`) for exactly this reason, and treat packed bytes with SIMD-within-a-register tricks (`__vsub4`, byte permutes). The same idea reappears in Image Flip and Threshold.
