## Overview
A data loader is the textbook case of **hiding a transfer behind compute**. Per training step the GPU computes for `C` and the next batch needs `T` to cross PCIe. Done in sequence, a step costs `C + T`; with the copy of batch `j+1` running while the GPU works on batch `j`, it costs `max(C, T)`. In the benchmark `C = 100 us` and `T = 85 us`, so overlap is worth almost 2x. The ingredients are standard (pinned memory, a second stream, events), but each of them can be wrong in a way that is silent, slow, or only occasionally corrupt.

## Clarifying the requirements
- *Access pattern:* an endless sequence of identical-size batches, read once each, in a fixed order that wraps around the dataset; a consumer kernel that takes `C` per batch, launched after every `dl_next` on the legacy default stream.
- *What dominates cost?* PCIe time `T` per batch (2 MiB at the pinned rate of 24 GB/s = 87 us; from pageable memory it would be 117 us and partly synchronous) against `C`. Once `T <= C`, the best possible loader is limited by the consumer alone.
- *Which limits bind?* `h2d <= (calls + 2) x batch`: you may be one batch ahead, not the whole dataset (the dataset is 256 MB; `peak <= 4 batches + 1 MB`). `memcpy_calls <= 2 calls + 8`: a wrapped batch is two contiguous runs, *not one copy per sample* (512 copies per batch would be 150,000 calls). `allocations <= 8`.
- *Semantics the tests pin down:* two ordering constraints, both enforced with events. **(1) Copy before read:** the consumer kernel starts reading right after `dl_next` returns, so stream 0 must wait for the copy of that batch ("Fast consumer" test: 4 MB batches read at once, an unsynchronised loader hands out half-copied buffers). **(2) Read before overwrite:** the copy into the other buffer must not start until the consumer kernels queued so far have finished ("Slow consumer" test: a 400 us consumer reads *after* spinning, so an early overwrite shows up as wrong data). Plus: wrap-around batches, `batch == num_samples`, `batch == 1`, create/destroy without `dl_next`.

## Design 1: one buffer, synchronous copy in dl_next
```include cuda/naive.cu
```
One device buffer. `dl_next` does a blocking `cudaMemcpy` of the batch (two for a wrapped one) from the pinned dataset and returns. Correctness is trivial: a `cudaMemcpy` on the default stream starts only after the consumer kernels of the previous batch have finished, and the host blocks until the data is there. All limits are met. But the timeline is `copy, compute, copy, compute, ...`: every step costs `C + T` plus the launch.

## Design 2: double buffer, a non-blocking copy stream, two events
```include cuda/solution.cu
```
- **Buffers and stream:** two device buffers (`j % 2` holds batch `j`), one copy stream created with `cudaStreamNonBlocking`, one event `ready[b]` per buffer and one event `consumed`. `dl_create` already starts the copy of batch 0.
- **`dl_next(j)` in three steps, none of which blocks the host:**
  1. `cudaStreamWaitEvent(0, ready[j % 2])`: the consumer kernels that the caller queues on stream 0 *after* this call wait for the copy of batch `j`;
  2. `cudaEventRecord(consumed, 0)` then `cudaStreamWaitEvent(copy_stream, consumed)`: the copy stream will not touch the other buffer until everything the caller queued before this call (the kernels on batch `j-1`) has finished;
  3. enqueue the copy of batch `j+1` into the other buffer (one `cudaMemcpyAsync` straight from the pinned dataset, two when it wraps) and record `ready` on the copy stream.
- **Why `cudaStreamNonBlocking`:** a stream created with plain `cudaStreamCreate` synchronises implicitly with the legacy default stream. The copy stream would then wait for the consumer kernels (and vice versa) and the overlap disappears *without any error*; the result is correct but as slow as Design 1.
- **Why pinned:** the dataset is already pinned, so `cudaMemcpyAsync` runs as a true DMA at full speed and is really asynchronous; no staging copy through a second host buffer is needed.

## Resource & performance analysis
```perf-table
```
Measured on the training benchmark (300 steps, 2 MiB batches, a 100 us consumer): Design 2 takes about **34 ms** (115 us per step: the 100 us consumer plus the launch, event and API costs), Design 1 about **63 ms** (210 us per step: 100 us + the 87 us copy + about 23 us of launches and a blocking call), 1.8x slower. Two tempting variants fall into Design 1's time: a copy stream created **without** `cudaStreamNonBlocking` takes 66 ms, and a loader that overlaps but calls `cudaStreamSynchronize(copy_stream)` inside `dl_next` takes 65 ms (the host waits for the copy of the *next* batch before it can queue the consumer of the current one). Resources: Design 2 moves 631 MB over PCIe (301 batches of 2 MiB: one batch of lookahead), holds 4 MiB of device memory in 2 allocations and issues 301 memcpy calls; Design 1 moves 629 MB (300 batches), holds 2 MiB in 1 allocation, 300 calls. The PCIe numbers on this machine are 24 GB/s pinned and 17.9 GB/s pageable, host to device.

## Trade-offs and alternatives
- **Prefetch depth.** One batch ahead is enough when `T < C`; if the copy is slower than the compute, more buffers cannot help (PCIe is the bottleneck), and when the copy time fluctuates (a shared disk, a decoder on the CPU) a deeper queue absorbs the jitter at the cost of memory. Real loaders have a queue of 2 to 4 batches.
- **CPU-side work.** Here the data is a contiguous slice of an already prepared pinned array. Shuffling, decoding, augmentation or collating samples into a batch happen on CPU threads that fill pinned staging buffers: the same double buffering shifts one stage to the left (workers fill, the copy stream uploads, the GPU consumes).
- **Events vs. stream synchronisation.** `cudaStreamSynchronize` / `cudaDeviceSynchronize` in the loader are correct and kill the overlap; events let the *GPU* order the work and the host run ahead.
- **Pageable datasets** can be copied with `cudaMemcpyAsync` too but go through a hidden staging buffer, which is slower and not fully asynchronous; `cudaHostRegister` (pin an existing allocation) is the usual fix.
- **Direct storage** (GPUDirect Storage, `cuFile`) skips the host for datasets that live on NVMe.

## Common mistakes
- Not making stream 0 wait for the copy (no `cudaStreamWaitEvent(0, ...)`, or waiting on the host with a sleep): **Wrong Answer** in the fast-consumer test (`941984 of 1024000 floats ... differ`).
- Not making the copy stream wait for the consumer before it overwrites a buffer: **Wrong Answer** (the slow-consumer test; with a tiny batch even Example 1).
- A copy stream without `cudaStreamNonBlocking`, or a `cudaStreamSynchronize` inside `dl_next`: **Accepted but bronze**, 1.8x slower than the reference.
- One `cudaMemcpyAsync` per sample, or a copy of a whole wrapped batch from `start` to beyond the end of the dataset: **Resource Limit Exceeded** (`memcpy_calls`) / garbage.
- Treating the dataset as non-circular (`start = j * batch % (N - batch + 1)`): **Wrong Answer** at the first wrap.
- Uploading the dataset (or more than one batch ahead): **Resource Limit Exceeded** (`h2d_bytes`, `device_bytes_peak`).
- Leaking the buffers, or destroying them while a copy is in flight without synchronising first: **Memory Leak** / sanitizer errors.

## Going further
Look at the `DataLoader` of PyTorch (`pin_memory=True`, `prefetch_factor`, `non_blocking=True`), NVIDIA DALI, and the `tf.data` prefetch stage; they implement this timeline with queues of batches and worker threads.
