## Overview
A buffer pool is a **memory allocator whose metadata lives on the host and whose payload lives on the device**. The GPU never has to know where blocks are: it only receives pointers. That one observation settles most of the design. `pool_alloc` and `pool_free` are plain host data-structure operations (nanoseconds to a few microseconds), the only device calls are one `cudaMalloc` in `pool_create` and one `cudaFree` in `pool_destroy`, and everything else is about choosing a data structure that makes allocation, free and merging of neighbours cheap even when thousands of blocks are live.

## Clarifying the requirements
- *Access pattern:* long, interleaved sequences of alloc and free with different sizes (here log-uniform from 1 byte to 64 KB), kernels using blocks in between. Blocks are short-lived compared to the pool.
- *What dominates cost?* The runtime calls. Measured on this machine: an isolated `cudaMalloc` + `cudaFree` pair of 16 KB takes **about 66 us**; freeing a 128 MiB allocation takes **1.27 ms** because it waits for the device and returns memory to the driver. Back-to-back small allocations in a tight loop are cheaper (about 1 to 2 us each) because the driver sub-allocates, but a real runtime issues them between kernels, where `cudaFree` has to synchronize with the work in flight. The pool pays for the device exactly once.
- *Which limits bind?* At most **4** allocation calls over the whole sequence kills "just call `cudaMalloc` per request" (the benchmark makes about 21,700 of them). Peak device memory is capped at the pool size plus 1 MB, so no side buffers. At most 64 KB of PCIe traffic rules out keeping the free list on the GPU and copying it back and forth. And fragmentation matters for correctness: the "merge neighbours" test fills the pool with 64 blocks, frees them in two interleaved passes, and then needs the whole capacity as **one** block.

## Design 1: a vector of blocks, first fit by linear scan
```include cuda/naive.cu
```
One slab, with every block (free or used) kept in a `std::vector` sorted by address. Allocation scans from the front for the first free block that is large enough and splits it; freeing scans for the block and merges with free neighbours. It is correct (it passes every test and every limit), but each operation costs O(number of blocks) for the scan *and* for the `vector::insert`/`erase` that shifts the tail. With about 8,000 live blocks (plus the holes between them) that is thousands of comparisons per operation.

## Design 2: address-ordered map for merging, size-ordered set for best fit
```include cuda/solution.cu
```
- The same single slab, but the free space is tracked in **two ordered containers**: `std::map<start, length>` answers "who is my left/right free neighbour?" in O(log n), and `std::set<(length, start)>` answers "what is the smallest free block that fits?" in O(log n) (`lower_bound({units, 0})`). Best fit keeps big blocks intact, which helps the "whole pool in one block" test and keeps fragmentation low in the random tests.
- Live blocks are in a hash map keyed by start unit, so `pool_free` finds the block length in O(1).
- Sizes are rounded up to 256-byte units, which keeps every returned pointer aligned (the slab from `cudaMalloc` is aligned to at least 256 bytes), and makes the bookkeeping units small integers.
- `pool_destroy` frees the slab even if blocks are still live. A leak here is the **Memory Leak** verdict.

## Resource & performance analysis
Measured end to end for the benchmark (40,000 operations on a 128 MiB pool, with a small kernel launched for every fourth block so that `cudaFree` has work to wait for):
```perf-table
```
Design 2 takes about **17 ms**, Design 1 about **25 ms** (1.5x slower; the gap grows with the number of live blocks because the scans are O(n)). A pool that forwards every request to `cudaMalloc`/`cudaFree` (the mistake this problem is about) takes about **112 ms** on the same sequence, 6.6x slower than Design 2, and the judge refuses it anyway: 21,741 allocation calls against a budget of 4 (**Resource Limit Exceeded**).
Where do Design 2's 17 ms go? A large part is the 5,000 small kernel launches of the benchmark itself (about 1.2 us each plus the gaps) and the one 128 MiB `cudaFree` (1.3 ms); the pool's own bookkeeping, 40,000 operations on ordered containers, is a few milliseconds. Nothing crosses PCIe: the resources card shows 0 bytes in both directions and 1 allocation.

## Trade-offs and alternatives
- **Bump / arena allocator** (a pointer that only moves forward, reset all at once): the fastest possible and perfect for per-request scratch space, but it cannot reuse a freed block until everything is freed. Frameworks use it for per-iteration temporaries.
- **Size-class free lists** (power-of-two bins, as in many slab allocators and in PyTorch's caching allocator): O(1) alloc/free, at the cost of internal fragmentation (up to 2x) and no cross-bin merging unless you add a buddy scheme.
- **Buddy allocator**: O(log capacity) with automatic merging of buddies and strict alignment, but rounds every request up to a power of two.
- **Stream-ordered allocation** (`cudaMallocAsync` with a memory pool): the driver does this for you and orders reuse with streams; it is a good production choice, and a good thing to compare against once you have written your own.
- **Growing pools**: a real runtime must not fail when the slab is exhausted; it adds a second slab (a list of slabs), which is why production pools never `cudaMalloc` a huge block up front. This problem fixes the capacity so that the judge can check overlaps exactly.
- **Stream safety** is the part that is easy to forget in real systems: a block freed by one stream and handed to another may still be in use by a kernel that was launched earlier. The judge in this problem uses the default stream, which serializes everything.

## Common mistakes
- Calling `cudaMalloc` for each request (or `cudaFree` for each free): correct, but **Resource Limit Exceeded** (`allocations = 500, but at most 4 is allowed`).
- Not rounding the size up to 256 bytes (or rounding to a smaller granule): **Wrong Answer**, "returned 0x...410, which is not 256-byte aligned".
- Not merging free neighbours when a block is freed: the "merge" test fails with **Wrong Answer** (`pool_alloc(262144 bytes) returned nullptr although enough memory is free`).
- Merging with a block that is not adjacent (or splitting a free block without moving its start): two live blocks end up sharing memory, **Wrong Answer** ("returned ..., which overlaps the live allocation #1001"), or the pattern check fails after a later `verify`.
- Forgetting `cudaFree` in `pool_destroy`, or keeping a global pool shared by all `BufferPool` objects: **Memory Leak**, or **Wrong Answer** in the two-pools test.
- An O(n) scan per operation (Design 1) is accepted but graded **silver** here (1.5x slower): the benchmark has thousands of live blocks.

## Going further
Look at how PyTorch's CUDA caching allocator (size classes, per-stream pools, block splitting and merging, `expandable_segments`), the CUDA stream-ordered allocator (`cudaMallocAsync`, `cudaMemPool_t`) and vLLM's block manager organize device memory. The paged KV cache (a later design problem) is a buffer pool whose block size is fixed, which makes the allocator trivial and fragmentation impossible.
