## Overview
This is a **state-on-device** design. The service never needs the raw values again after a batch has been processed, so the right state is not "the data" but "a summary of the data that can be merged": count, mean, `M2` (the sum of squared deviations from the mean), min and max. Two summaries merge into one summary (Chan's formula), so a batch is reduced to one summary, a sliding window is a merge of the last `window` summaries, and "everything" is a running merge. The raw floats cross PCIe once and are forgotten.

The numerical part is the trap that makes this Medium. `variance = E[x²] − E[x]²` loses every digit when the mean is large against the standard deviation (the "mean 100,000, std 1" test: `E[x²]` is about `10¹⁰` and the variance is 1). Welford's update and Chan's merge never form a large sum of squares.

## Clarifying the requirements
- *Access pattern:* many small pushes with an occasional big one, a query every few pushes. The queries are tiny (5 numbers twice), so per-call latency matters much more than bandwidth.
- *What dominates cost?* Measured on this machine: a pageable 16 KB `cudaMemcpy` host-to-device costs **4.5 us**, the asynchronous variant returns after **1.4 us** (the data is staged in pinned memory by the driver, then the copy proceeds in stream order), a kernel launch **1.4 us**, and a synchronous 40-byte device-to-host copy **4.1 us** (launch plus wait for a kernel: **6.8 us**). So the sum of all the *waiting* is what a push costs. For the large batches PCIe itself shows up: 262,144 floats is 1 MB, about 58 us at 17.9 GB/s.
- *Which limits bind?* `h2d ≤ pushed bytes + 4 KB` means no resending, and `device_bytes_peak ≤ 4 × largest batch + ...` rules out keeping the stream on the device. `allocations ≤ 8 + log2(largest batch)` rules out allocating per push *and* growing the staging buffer to the exact size each time (the "every batch is larger than the one before" test makes 304 allocations that way). The window semantics are in the tests: empty batches occupy window slots, and a huge value in an old batch must stop influencing `recent.min`/`recent.max` once it has left the window.

## Design 1: per-batch reduction on the GPU, state on the host
```include cuda/naive.cu
```
Each push uploads the batch, summarizes it with one block, and copies the 40-byte summary back **immediately**; the host keeps a deque of summaries and merges them at query time. It is correct, numerically sound, and within every limit. Two costs: every push ends with a device-to-host copy, which makes the host wait for the kernel (a full round trip in the middle of a stream of pushes), and a single block summarizes even the 1 MB batches (its slowest instance takes 0.9 ms).

## Design 2: summaries stay on the device, pushes are asynchronous
```include cuda/solution.cu
```
- **Device state:** a ring of `window` summaries, one running total summary, a few partials and an output slot. Everything is allocated in `stats_create`.
- **A push** is three asynchronous stream operations: an async copy into a geometrically growing staging buffer; `batch_partials` (up to 32 blocks, each thread handles groups of 4 values with no per-value division, then a tree merge in shared memory); and `batch_finish`, a one-thread kernel that merges the partials, writes the ring slot `pushes mod window` and merges into the total. **No device-to-host copy and no synchronization.** The host immediately returns to the caller, which can prepare the next batch while the GPU works.
- **A query** launches one kernel that merges the ring in parallel and writes both answers into one 80-byte slot; one `cudaMemcpy` brings it back. That copy is where the host waits for everything pushed so far.
- **Why a ring of summaries** and not a subtracted running total: mean and `M2` could be "un-merged", but `min` and `max` cannot. With a ring the expired batch simply falls out of the merge.
- **Empty batches** run `batch_finish` with zero partials, which writes an empty summary into the slot: the window counts pushes, not values.

## Resource & performance analysis
Measured end to end on 10,000 pushes (135 MB in total, 0.5% of them 1 MB each) with a query every 10 pushes:
```perf-table
```
Design 2 takes about **138 ms**, Design 1 about **281 ms** (2.0x slower). The profile explains it. Design 2's kernels take 7.8 us (`batch_partials`) plus 1.8 us (`batch_finish`) per push on average, and the host is never blocked between queries, so the GPU is the bottleneck. Design 1's kernel takes 16 us per push on average (one block), and the host additionally waits for it on every push (10,000 synchronous 40-byte copies, 14.7 us each in the profile including the wait). Transfers are not the issue here: 135 MB at the measured 17.9 GB/s pageable rate is 7.5 ms.

Resource card for Design 2: host-to-device = exactly the bytes pushed, device-to-host = 80 bytes per query, at most 11 allocations (the 4 fixed ones plus 7 doublings of the staging buffer, 4,096 to 262,144 floats), 0 bytes leaked.

## Trade-offs and alternatives
- **Fewer, bigger transfers:** coalescing several small pushes into one copy (a staging ring on the host) saves per-call latency, but delays the data; the API says the caller's buffer is valid only during the call, so a copy into your own pinned staging buffer is the price.
- **Pinned staging buffer** (`cudaMallocHost`): faster for large batches (24 GB/s instead of 18 GB/s) and truly asynchronous copies, at the cost of one extra host memcpy per push, which does not pay for small batches.
- **Streams:** two staging buffers and two streams would overlap the next upload with the current reduction; the stream-ordered single buffer here already overlaps the *host* work with the GPU work, which is all this latency-bound workload can use.
- **Exact windows on the host:** keeping the window ring on the host (as Design 1 does) is simpler and the right choice if you cannot afford a device-to-host copy per push, because the ring has to come back somehow; with a device ring only the final answer travels.
- **Float accumulation** would halve the arithmetic and is wrong whenever the mean is large. Consumer GPUs run double precision at 1/64 of the single-precision rate, which does not matter for 5 numbers per batch but would for a per-element histogram.

## Common mistakes
- `E[x²] − E[x]²`, or accumulating in `float`: **Wrong Answer** on the large-offset test (`all.variance = 1.00586891174, expected 1.00586906744` for the double sum-of-squares).
- Windowed `min`/`max` taken from the running totals (or "subtracting" the expired batch): **Wrong Answer** (`recent.min = 1, expected 4`).
- Not counting empty batches as pushes: **Wrong Answer** (`recent.count = 100, expected 0`).
- Recomputing the window from raw data kept on the host and re-uploaded at every query: **Resource Limit Exceeded** (h2d bytes and allocations).
- Allocating per push or growing the staging buffer to the exact size every time: **Resource Limit Exceeded** (`allocations = 304, but at most 21`).
- Forgetting to free the staging buffer in `stats_destroy`: **Memory Leak**.

## Going further
Online and distributed statistics (Welford, Chan's parallel algorithm, t-digest and other mergeable sketches) are the standard tools in monitoring systems; the same "mergeable summary" idea underlies two-level reductions in cub/Thrust and the cross-device `allreduce` of batch-norm statistics in deep-learning frameworks (SyncBatchNorm).
