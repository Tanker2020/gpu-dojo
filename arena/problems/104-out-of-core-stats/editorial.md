## Overview
When the data is bigger than the device, the GPU stops being a place where data *lives* and becomes a **filter that data flows through**. The design questions are: what is the smallest state that must outlive a chunk (here: a sum, a min, a max and 256 counters, about 1 KB), where does it live (on the device, so it never travels), and how large and how many chunk buffers do you need.

## Clarifying the requirements
- *Access pattern:* one sequential pass over 2 GiB; each element is read once. Combining operators (sum, min, max, histogram add) are associative and commutative, so chunks can be folded into the totals in any order.
- *What dominates cost?* Uploading 2 GiB. On this machine pinned host-to-device runs at **24.0 GB/s (measured)**, so the lower bound is `2147 MB / 24.0 GB/s ≈ 89.5 ms`. Reducing a 32 MB chunk on the GPU is a memory-bound pass at hundreds of GB/s: far shorter than uploading it.
- *Which limits bind?* The 128 MB device budget (the array is 16 times bigger), and `h2d ≤ 4n + 1 MB` (no re-uploads).

## Design 1: Chunks, one stream, one buffer, strictly sequential
```include cuda/naive.cu
```
Copy a chunk, reduce it, wait, repeat. Memory is 32 MB plus a kilobyte, so the budget is respected. During every reduction the copy engine idles; during every copy the SMs idle.

## Design 2: Double-buffered chunks on two streams
```include cuda/solution.cu
```
- Two 32 MB buffers, one per stream: while stream 0 reduces chunk `c`, stream 1 is uploading chunk `c+1`.
- All state lives in one `Acc` structure on the device (sum, min and max bits, 256 counters), updated with atomics: `atomicAdd(double)` for the sum, `atomicMin/Max` on the **bit pattern** of the float (for non-negative floats the unsigned integer order equals the float order), and a per-block shared-memory histogram merged once per block.
- Only the final 1 KB travels back to the host.

## Resource & performance analysis
Upload bytes: exactly `4n` for both designs. Device peak: 32 MB (Design 1) and 64 MB (Design 2), both far below the 128 MB budget.

Measured end to end for 2 GiB:
```perf-table
```
Design 2 takes about **91 ms** (23.6 GB/s, i.e. 98% of the measured 24.0 GB/s pinned PCIe rate) and Design 1 about **97 ms**. The problem is therefore **transfer-bound**: whatever the kernel does is cheap next to PCIe, and the best a design can achieve is to hide the kernels behind the copies, which gains about 6% here. That is why `perf` is false for this problem: the grade is about the memory budget and correctness (a design that keeps the whole array on the device fails the budget), not a race against the line rate.

## Trade-offs and alternatives
- **Larger chunks** reduce the number of calls (64 here) but increase the tail that cannot overlap; 16-64 MB is a good range for PCIe 4.0.
- **Zero-copy** (`cudaHostAlloc` mapped memory, kernels read host memory directly over PCIe) needs no device buffers at all and reads each element once; it reaches roughly the PCIe rate too, but it is fragile (latency-bound access patterns collapse) and it hides the transfer from the resource counters.
- **Per-chunk results** copied to the host and merged on the CPU work but turn the tiny final transfer into many; keeping the running totals on the device is simpler and cheaper.
- **Float accumulation** (a single float sum, or atomics into a float) is the classic numerical trap: summing 5e8 values of magnitude 0.3 in float loses most digits.

## Common mistakes
- Allocating a device buffer for the whole array: **Resource Limit Exceeded** (`device_bytes_peak`) on the large tests (and a *Runtime Error* for 2 GiB on small GPUs).
- Forgetting the tail chunk (`n` not a multiple of the chunk size) or off-by-one in the last chunk's length: **Wrong Answer** in the 33,554,435 test (the planted maximum is the last element).
- Reusing one chunk buffer from two streams without synchronization: **Wrong Answer** (a chunk is overwritten while still being read), typically visible as wrong counts at chunk boundaries.
- Summing in float: **Wrong Answer** with a message about the sum tolerance.
- Resetting the accumulators on every chunk instead of once: **Wrong Answer** (only the last chunk counts).
- Forgetting to free a buffer or destroy a stream path: **Memory Leak**.

## Going further
This is the shape of every out-of-core job: external-memory sorting ([problem 105](#/arena/out-of-core-sort)), streaming analytics, training-data pipelines. For associative summaries you never need more than one chunk plus the running state on the device.
