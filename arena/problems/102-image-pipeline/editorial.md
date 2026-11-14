## Overview
An image pipeline is a chain of simple neighbourhood kernels. Each kernel is cheap; the design question is *where the data lives between them*. The tempting "one function per stage" structure, where each stage uploads its input and downloads its output, moves the 64 MB intermediates over PCIe four extra times. Keeping every intermediate on the device means the only PCIe traffic is the 192 MB image in and the 64 MB edge map out.

## Clarifying the requirements
- *Access pattern:* each stage needs a 5×5 or 3×3 neighbourhood of the previous stage, so a stage can only start when the previous one is finished for the *whole* image. That makes each stage its own kernel launch (the kernel boundary is the grid-wide barrier).
- *What dominates cost?* At 8192 × 8192: upload 192 MB, download 64 MB, and three kernels over 64 MB images. On this machine pageable PCIe runs at about 17.9 GB/s up and 17.3 GB/s down (measured), so the copies take about `192/17.9 + 64/17.3 ≈ 14.4 ms`; device memory runs at ~672 GB/s, so one 64 MB pass takes about 0.2 ms at peak.
- *Which limits bind?* `h2d ≤ 1.02 × input` and `d2h ≤ 1.02 × output` forbid round trips; `device_bytes_peak ≤ 8·H·W` leaves room for the RGB image (3 B/px) plus four stage images of 1-2 B/px, but not for float intermediates (4 B/px each).

## Design 1: One kernel per stage, separate buffers, direct 25-tap blur
```include cuda/naive.cu
```
Correct and within every limit: all four stages keep their results in device buffers (`gray`, `blur`, `mag` as `uint16_t`, `out`), and the blur reads the 25 taps directly. Two things are wasteful: the 2-byte `mag` image makes the Sobel/threshold boundary move 256 MB of extra traffic (write plus read), and the double loop recomputes the weight products.

## Design 2: Three kernels, intermediates stay on the device, Sobel and threshold fused
```include cuda/solution.cu
```
- One upload, one download; `d_gray` and `d_blur` never leave the GPU.
- Sobel and threshold are fused so the magnitude image is never stored.
- Blur uses a row-first accumulation (five horizontal taps per row, then the vertical weight) and a 32 × 8 block so a warp reads 32 consecutive bytes of a row; the 5-row window is served by L1/L2.
- Buffers are allocated and freed inside `solve`; a large `cudaMalloc`+`cudaFree` pair costs about 1 ms here (measured for 64 MB), so the four buffers are a visible but minor part of the total; keeping buffers between calls would need state, which this problem does not allow.

## Resource & performance analysis
Measured on this GPU: PCIe pageable 17.9 GB/s up, 17.3 GB/s down. Pinned memory would be 24.0 / 26.4 GB/s, but this problem hands you pageable buffers, so a pinned staging copy would cost an extra memcpy through system RAM and gain nothing.

Per run at 8192 × 8192: 201 MB up, 67 MB down. The image upload and the edge-map download are the entire PCIe budget.

```perf-table
```
Measured end to end: Design 2 takes **24.2 ms** and Design 1 **27.2 ms** (12% slower, still within the gold band of 15%). So the kernels are not free (the 2-byte `mag` image and the unblocked 25-tap loops cost Design 1 about 3 ms), but the transfers (about 15 ms at the measured pageable rates) and the allocations are most of both times. Because the spread between a careless and a careful kernel stays within a small factor, this problem is graded on its resource budget (`perf` is false) rather than on a race: the lesson is that the data stays on the device. A design that round-trips the gray image to the host and back adds 128 MB of transfers (about 7 ms) and a *Resource Limit Exceeded* verdict.

## Trade-offs and alternatives
- **Overlap by tiling the image into bands** (with halos of 3 rows for the blur plus Sobel) would let compute for band *i* overlap the upload of band *i+1*, but with pageable host memory the driver stages the copies synchronously, so little overlap is possible; problem 103 shows the pinned-memory version of this idea.
- **Separable blur** (horizontal pass, vertical pass) needs two buffers but only 10 taps instead of 25; for a 64 MB image the kernel is already tiny next to the copies.
- **Shared-memory tiling** of the stencil reduces L1/L2 traffic; not needed here.

## Common mistakes
- Copying the gray (or blur) image back to the host for the next stage, or re-uploading: **Resource Limit Exceeded** (h2d_bytes / d2h_bytes).
- Using `float` intermediates for all four stages (`4·H·W` each): **Resource Limit Exceeded** (device_bytes_peak).
- No clamp-to-edge (reading `gray[-1]` at the border) or wrong rounding (`+128` forgotten): **Wrong Answer** on the tiny images, or **Memory Error** if it reads out of bounds yet the output happens to match.
- A 1D launch for the 2D stencils with `W` not a multiple of the block size: **Wrong Answer** on the 33 × 65 test.
- Missing `cudaFree` for one of the stage buffers: **Memory Leak**.

## Going further
Real pipelines (OpenCV's CUDA modules, NVIDIA NPP, video decoders) keep frames resident and chain kernels or fuse them. Look at how a halo-based band decomposition lets you process images larger than device memory, which is the subject of [problem 104](#/arena/out-of-core-stats).
