## Overview
Sorting is where out-of-core design gets interesting: unlike a sum or a histogram, the output depends on every input element and cannot be streamed with a small running state. The standard recipe is **run generation + combination**: sort chunks that fit on the device (*runs*), then combine them. This problem is about how to combine them, and what that choice costs in PCIe traffic and host time.

## Clarifying the requirements
- *Dimensions:* 1 GiB of keys, 256 MB on the device. A radix sort needs two copies (ping-pong), so a run is at most 128 MB = 32M keys; with two streams in flight the runs are 32 MB or so.
- *Cost model, measured on this machine:* pinned PCIe 24.0 GB/s up / 26.4 GB/s down. One crossing of 1 GiB in each direction costs `44.7 + 40.7 = 85 ms` if serialized; a design that crosses twice has a lower bound of ~170 ms of transfers (less when overlapped).
- *Which limits bind?* The 256 MB device budget (forces runs), and `h2d, d2h ≤ 2.05 × data`: at most two passes over PCIe. The CPU is allowed, but it is a single core.

## Design 1: Sort runs on the GPU, merge on the CPU
```include cuda/naive.cu
```
Pass 1 sorts 16M-key runs on the GPU one after the other (one stream, nothing overlaps). The 16 sorted runs stay in `h_data`, and the host merges them pairwise with `std::merge` (four rounds over all the data). Everything is correct and the PCIe traffic is minimal (1 GiB each way), but the work moves to a single CPU core: roughly 3.5 s in total in my measurement, of which the host merge is by far the largest part.

## Design 2: Sort runs, then partition by value and sort again (no merge)
```include cuda/solution.cu
```
1. **Run generation:** 8M-key runs, two streams, each stream with its own 64 MB ping-pong pair. Sorted runs are written to a pinned scratch buffer. Uploads, sorts and downloads of different runs overlap.
2. **Splitters by multi-sequence selection:** for each target rank `j · 8M`, binary-search the key *value* `v`: `count(<= v)` is a sum of `std::upper_bound` over the 32 sorted runs. The smallest `v` with `count >= target` is the splitter; keys equal to `v` are taken run by run until exactly the target rank is reached, so every segment has exactly 8M keys, even with a million duplicates (this is what makes the "all keys equal" test work: a sample-based splitter would put everything in one segment and blow the memory budget).
3. **Segment sort:** a segment is the union of one contiguous slice from each run, so the K slices are uploaded (32 small copies), sorted on the GPU, and written to their final place in `h_data`. Segments occupy disjoint value ranges, so there is *no merge*.

PCIe traffic is two round trips (2 GiB up, 2 GiB down), within the 2.05x limit.

The GPU sort is a least-significant-digit radix sort: 8 passes of 4 bits. Each pass runs three kernels: count digits per 4096-key tile, one block that exclusive-scans the `16 x tiles` counters (digit-major, so the output offsets of all tiles of digit 0 come first), and a stable scatter where each thread owns 16 consecutive keys, ranks them with per-thread digit counters in shared memory (column `t` of a `[16][256]` array: bank = `t % 32`, conflict-free) and a warp-scan of the 256 per-thread counters of each digit.

## Resource & performance analysis
Measured on this GPU, n = 2^28 random keys:
```perf-table
```
- Design 2 ≈ **0.49 s**; Design 1 ≈ **3.5 s** (7.1x slower, *very slow* tier). The difference is the host: a single-core merge of 1 GiB takes seconds, while the pipelined GPU passes cost about 0.17 s of PCIe time plus the sorts, partly hidden behind transfers.
- Device memory: 128 MB for both designs (peak is two 64 MB pairs in Design 2, one 128 MB pair in Design 1), half the budget.
- Pinned scratch: Design 2 uses 1 GiB of extra pinned memory, which is why the limits allow `4n` bytes. A pageable scratch buffer would slow pass 2 (18 GB/s) and still work.

## Trade-offs and alternatives
- **GPU merging** (merge-path, two sorted runs at a time, streaming) keeps one PCIe round trip per merge level and needs a more complex kernel; with K = 32 runs it would need 5 levels, which is more PCIe traffic than the two-pass scheme.
- **Sample sort with sampled splitters** is simpler than exact selection but gives unequal segments; with many duplicates one segment can exceed the device. Exact selection (or a tie-breaker on position) is the robust choice.
- **Bigger runs** (use more of the 256 MB) mean fewer runs and cheaper selection; smaller runs give better overlap. The pipeline fill and drain matter little at 32 runs.
- **Sanitizers:** compute-sanitizer is far too slow for the multi-chunk tests (they are marked heavy and skipped under it), so memcheck only covers the single-run path of your code; take extra care with the offsets of the multi-run path.
- **Radix width:** 4-bit digits need 8 passes; 8-bit digits halve the passes but need 256 counters per thread or a different ranking scheme.

## Common mistakes
- A one-chunk-per-stream scheme that shares the ping-pong buffers between streams: **Wrong Answer** (or garbage under load) because runs overwrite each other.
- Splitters that ignore duplicates: with all keys equal the segment is either empty or the whole data, exceeding the device budget: **Resource Limit Exceeded** or a **Runtime Error** (an allocation fails or `cudaMemcpy` writes past a buffer).
- An unstable radix scatter (an LSD radix sort *requires* stable passes): **Wrong Answer**.
- Forgetting the tail run (`n` not a multiple of the run length): **Wrong Answer** in the 20,000,001 test.
- Re-uploading data a third time (for example a three-pass design): **Resource Limit Exceeded** (`h2d_bytes`).
- Forgetting `cudaFreeHost` for pinned scratch: **Memory Leak** is for device memory only, but the pinned-bytes counter still reports it; allocating more pinned memory than allowed is **Resource Limit Exceeded**.

## Going further
GPU database engines and MapReduce frameworks use exactly this structure (external-memory sample sort). Look at multi-way merge with a tournament tree on the CPU, at the CUB `DeviceRadixSort` "onesweep" design (decoupled look-back replaces the separate scan kernel), and at [problem 84](#/arena/radix-sort), which asks for the in-memory sort on its own.
