## Overview
A GPU computes on data in its own memory. A *Program* problem hands you data in host memory, so your code owns the whole life cycle: **allocate, upload, compute, download, free**. The kernel is the same one-line `C[i] = A[i] + B[i]` as in [problem 1](#/arena/vector-add); what is new is everything around it, and, as the numbers below show, the transfers cost far more than the kernel.

## Clarifying the requirements
- *What dominates the cost?* Moving 12 bytes per element across PCIe (two uploads, one download) versus 12 bytes per element across GDDR (two loads, one store). PCIe is 25-30x slower than device memory on this machine (see the measurements below), so the transfers decide the runtime and the kernel is nearly free.
- *Which limits bind?* 3 allocations, `8N` bytes up, `4N` bytes down, 0 bytes leaked. A correct program that follows the natural order meets all of them. They exist to catch programs that copy more than necessary or forget to free.
- *Who owns what?* Host pointers belong to the caller; device buffers belong to you and must be freed before `solve` returns.

## Design 1: Allocate, copy, launch, copy back, free
The straightforward program, with no error handling at all:

```include cuda/naive.cu
```
It is correct, it meets every limit, and it is what most tutorials show. It fails the real world in one way: if the second `cudaMalloc` fails (device out of memory), the first allocation leaks and the later calls run on null pointers.

## Design 2: The same, with an error-safe cleanup path
```include cuda/solution.cu
```
- Every CUDA call is checked; a `goto done` (or an RAII wrapper in C++ code) funnels every exit through the same `cudaFree` calls. `cudaFree(nullptr)` is defined to be a no-op, so cleanup needs no bookkeeping about which allocations succeeded.
- `cudaGetLastError()` right after the launch catches invalid launch configurations, which are *not* reported by the launch itself.
- The final blocking `cudaMemcpy` on the default stream waits for the kernel, so `h_C` is complete when `solve` returns.

## Resource & performance analysis
On this machine (RTX 4070 Ti SUPER on PCIe 4.0 x16) I measured, for a 512 MB buffer, **17.9 GB/s host-to-device and 17.3 GB/s device-to-host from pageable memory**, and **24.0 GB/s and 26.4 GB/s from pinned memory**. Device memory runs at ~672 GB/s.

For `N = 25,000,000` the program moves 200 MB up and 100 MB down: about `300 MB / 17.6 GB/s ≈ 17 ms` of copying against about `0.5 ms` of kernel (the ~630 GB/s vector-add of problem 1). Pageable copies go through a staging buffer in the driver, which is why pinned memory is 35% faster. The measured end-to-end time is **23.6 ms** (about 3 ms of that is three `cudaMalloc`/`cudaFree` pairs and the launch; the copies are the rest), i.e. 13 GB/s counting 12 bytes per element, against 630 GB/s for the kernel alone. The benchmark is dominated by copying, which is why this Easy problem only asks for correctness plus resource hygiene.

```perf-table
```

## Trade-offs and alternatives
- **Pinned host memory** (`cudaMallocHost`) would raise the copy speed to ~25 GB/s, but pinning costs time too, and the caller here gave you pageable memory; see [problem 103](#/arena/overlapped-transform) for when it pays.
- **Streams**: with three independent transfers you could overlap the two uploads with each other only on a pinned buffer and a copy engine each; there is nothing worth overlapping at this size.
- **Do not compute on the host**: the point of the exercise is the GPU path.

## Common mistakes
- Forgetting one `cudaFree` (or returning early on an error path): **Memory Leak**.
- Copying an input twice (for example a second `cudaMemcpy` "to be safe"), or allocating a fourth buffer: **Resource Limit Exceeded** (names the limit and your value).
- Copying the result back with the wrong size or direction: **Wrong Answer** (or a **Runtime Error** from `cudaErrorInvalidValue`).
- No bounds guard in the kernel with `N` not a multiple of the block size: **Wrong Answer** on the `N = 257` test or a **Memory Error**.
- Reading `h_C` for results before the copy finished (an *asynchronous* copy into pageable memory followed by no synchronize): **Wrong Answer**.

## Going further
Real services keep device buffers alive between calls (see [problem 114](#/arena/mlp-inference-server)) and use pinned staging buffers with streams ([problem 103](#/arena/overlapped-transform)). Look at RAII wrappers (`std::unique_ptr` with a custom deleter) as the C++ answer to the cleanup path.
