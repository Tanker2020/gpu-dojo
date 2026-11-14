## Overview
A GPU can do three things at once: copy data to the device, run kernels, and copy data back (the card has one DMA engine per direction, `asyncEngineCount = 2` here). A program that does them one after another, `H2D, kernel, D2H`, keeps two of the three units idle at any moment. Splitting the array into chunks and giving consecutive chunks to different CUDA streams turns the three phases into a **software pipeline**, so the total time drops from the sum of the phases toward the largest one.

## Clarifying the requirements
- *Access pattern:* purely elementwise, so chunks are independent, and nothing has to be exchanged between them.
- *What dominates cost?* I measured on this machine (RTX 4070 Ti SUPER, PCIe 4.0 x16): **pinned 24.0 GB/s host-to-device and 26.4 GB/s device-to-host; pageable 17.9 / 17.3 GB/s**. A GiB therefore takes about 44.7 ms up and 40.7 ms down from pinned memory. With `rounds = 96` the kernel needs about 30 ms for the whole array (derived from the measurements: naive total minus both copies minus about 2 ms of `cudaMalloc`/`cudaFree`).
- *Which limits bind?* Each byte may cross PCIe once. The device-memory limit is generous (the whole array in and out would fit), but the better design needs only a small ring of chunk buffers, which also removes the one-gigabyte `cudaMalloc`.
- *Overlap check:* a 512 MB pipeline experiment gave 48.5 ms with one stream and 25.5 ms with four. Copy/compute overlap really works on this GPU.

## Design 1: Upload everything, compute, download everything
```include cuda/naive.cu
```
Correct and within the limits, but strictly sequential: `44.7 + ~30 + 40.7 + malloc` is the 118 ms measured. Only one of the three engines is busy at any time.

## Design 2: Chunked, multi-stream pipeline
```include cuda/solution.cu
```
- The array is cut into 32 MB chunks; chunk `c` runs `H2D -> kernel -> D2H` on stream `c % 4` with that stream's own device buffer. Operations on one stream are ordered, so a buffer is never reused before the previous chunk has left it.
- Different streams are free to run concurrently: while one chunk computes, the next is uploading and the previous is downloading. The two copy engines serve the two directions at the same time.
- Device memory is 4 x 32 MB = 128 MB instead of 2 GiB.
- `cudaMemcpyAsync` is only really asynchronous for **pinned** host memory (which is why the problem gives you pinned buffers). With pageable memory the driver stages through an internal buffer and the overlap largely disappears.

## Resource & performance analysis
The pipeline is bounded by its slowest stage, the 44.7 ms upload, plus the time to fill and drain it (the first chunk's upload and the last chunk's download cannot overlap with anything). Measured end to end: **51.6 ms for Design 2 versus 118.2 ms for Design 1** (2.3x faster), against a lower bound of 44.7 ms (everything else hidden behind the upload).
```perf-table
```
Pipeline mathematics: with `k` chunks the time is about `max(U, K, D) + (U + K + D - max(U, K, D)) / k`; more chunks shrink the fill/drain term, but each chunk needs launch overhead (about 1.2 microseconds per launch measured) and a copy call, so 32-64 chunks of 16-32 MB is the sweet spot.

## Trade-offs and alternatives
- **More streams** than 3-4 add nothing: three engines, three stages in flight.
- **Events** let you build deeper pipelines (for example a separate compute stream, with explicit dependencies); with independent chunks per-chunk streams are simpler.
- **Smaller device ring** (2 buffers) works but leaves less slack when copy and kernel times fluctuate.
- **Unified memory with prefetching** is possible but slower and less predictable on this card.

## Common mistakes
- Forgetting `cudaStreamSynchronize`/`cudaDeviceSynchronize` before returning (the host buffers are read before the last copy lands): **Wrong Answer**, and flaky.
- Issuing the copies on the default stream or from pageable memory: still correct, but no overlap, a single-stream time and a **slow/very slow** tier.
- Sharing one device buffer between streams: chunks overwrite each other: **Wrong Answer** (typically at chunk boundaries).
- Using a chunk size that does not divide `n` and dropping the tail (or reading past it): **Wrong Answer** on the tests where `n` is not a multiple of the chunk size, or **Memory Error**.
- Not destroying the streams or freeing the ring: **Memory Leak** (device buffers) after `solve` returns.
- Allocating a second whole-array staging buffer in pinned memory: **Resource Limit Exceeded** (`pinned_host_bytes`).

## Going further
Real systems do exactly this for video frames, model weights streaming, and out-of-core training data. See [problem 104](#/arena/out-of-core-stats) for data that does not fit at all, and [problem 119](#/arena/prefetching-dataloader) for the same idea in a stateful API.
