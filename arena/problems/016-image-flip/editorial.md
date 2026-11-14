## Overview
Flipping an image is a gather along the column axis: output pixel `(row, col)` copies input pixel `(row, W - 1 - col)`. The main hazard is the pixel layout. The channels of one pixel are adjacent bytes, so reversing the *bytes* of a row (which a flat reversal would do) also reverses the channel order and swaps R with B. The index arithmetic is the same row-major arithmetic as in [Puzzle 7](#/puzzles/p07_blocks_2d); the pixel-vs-byte distinction is what this problem teaches.

## Approach 1: One thread per output byte
### Intuition
Treat each output byte independently: thread `t` computes its pixel `p = t / C`, channel `k = t % C`, row `p / W`, column `p % W`, and copies the byte at the mirrored pixel. It needs an integer divide and modulo by the run-time value `C` and moves a single byte per thread, but it is trivially correct.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Traffic `2 * H * W * C` bytes. Several integer divisions per byte, but those are cheap next to the DRAM latency.

## Approach 2: One thread per output pixel
### Intuition
Thread `(row, col)` copies the `C` bytes of input pixel `(row, W - 1 - col)` to output pixel `(row, col)`. A warp spans 32 consecutive pixels, so its reads (descending pixel order) and writes (ascending) are contiguous `32 * C`-byte ranges. No division is needed, and the channel loop keeps each pixel's bytes together.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Same traffic; `H * W` threads instead of `H * W * C`.

## Performance on your GPU
```perf-table
```
The 4096 x 6144 x 3 image is 75 MB each way, so the benchmark exceeds the 48 MB L2. Measured here: the per-pixel kernel takes 0.255 ms (593 GB/s of effective traffic against a ~672 GB/s peak) and the per-byte kernel 0.507 ms (298 GB/s). The per-byte version is 2.0x slower: it launches three times as many threads, each moving a single byte with 64-bit divisions in front, so the memory system sees tiny scattered requests. The gap is real but modest, which is why the problem is graded on performance: a pixel per thread is the simple pattern to learn.

## Common mistakes
- **Reversing bytes instead of pixels** (`out[idx] = in[rowStart + (W*C - 1 - k)]`): the flip is right but the channel order within each pixel is reversed. *Wrong Answer*, caught by the multi-channel tests.
- **Flipping vertically** (row mirrored instead of column): *Wrong Answer*.
- **Off-by-one in the mirror** (`W - col` instead of `W - 1 - col`): reads one pixel past the row (or the buffer). *Wrong Answer* or *Memory Error*.
- **Guarding only one dimension**: threads of the last block row/column write outside the image.
- **Ignoring `C`** in the index (using `row * W + col` as a byte offset): only correct for `C = 1`. *Wrong Answer*.

## Going further
Flips, rotations and crops are the data augmentations of vision training pipelines; they are usually fused into the decode or resize kernel so the image is read from DRAM only once. A vertical flip is a plain per-row copy (`cudaMemcpy2D` with a negative pitch trick or row-wise copies). See Reverse Array and Matrix Transpose.
