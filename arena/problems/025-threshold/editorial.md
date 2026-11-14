## Overview
Thresholding does one compare per byte, so it is limited purely by memory transactions. The lesson is *granularity*: a thread that handles a single byte issues byte-sized loads and stores, which wastes issue bandwidth, while a thread that processes four pixels with a 32-bit load and store moves the same data with a quarter of the instructions. See [Puzzle 6](#/puzzles/p06_blocks).

## Approach 1: One thread per byte
### Intuition
`out[i] = image[i] > T ? 255 : 0`. Trivially correct, but 100M threads each load and store a single byte; warp-level coalescing still merges them into 32-byte segments, but the instruction count is 4x higher.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `2 * N` bytes; instruction count proportional to `N`.

## Approach 2: Four pixels per thread
### Intuition
Treat the buffers as `uchar4`: one 4-byte load, four compares, one 4-byte store. Handle the last `N % 4` bytes with a few scalar threads (the `uchar4` cast needs the base pointer aligned to 4 bytes, which `cudaMalloc` guarantees).

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same `2 * N` bytes of traffic; a quarter of the load/store instructions and threads. Threshold semantics: strictly greater than `T`.

## Performance on your GPU
```perf-table
```
N = 100,000,000 bytes: 200 MB of traffic. Measured: 0.320 ms (624 GB/s, near the ~672 GB/s peak) for the vectorized kernel against 0.481 ms (416 GB/s) for one thread per byte, 1.5x slower. The one-byte-per-thread version is limited by LSU throughput, not DRAM.

## Common mistakes
- **`>=` instead of `>`**: pixels equal to `T` flip. *Wrong Answer* (the examples and the `T = 255` test catch it).
- **Forgetting the tail** `N % 4`: the last 1-3 pixels stay unwritten. *Wrong Answer* (the 4099 and 4101 tests).
- **Signed `char` comparison**: if you read as `char` instead of `unsigned char`, pixels above 127 become negative and compare wrongly. *Wrong Answer*.
- **Writing `1` instead of `255`**: *Wrong Answer*.
- **Unaligned vector access** (casting a pointer offset by 1): misaligned address error. *Runtime Error*.

## Going further
Image kernels commonly process 4 or 16 bytes per thread (`uchar4` / `uint4`) for exactly this reason. Real pipelines fuse the threshold with the previous grayscale or blur stage to avoid the separate pass entirely. See Color Inversion and Image Flip.
