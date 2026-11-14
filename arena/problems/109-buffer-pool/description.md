You are writing the memory manager of a GPU inference runtime. Requests come and go all day, each needing a scratch buffer of a different size for a short time. Calling `cudaMalloc` and `cudaFree` for every request is far too slow (each call costs tens of microseconds and `cudaFree` also waits for the device), so the runtime asks the GPU for one big slab once and hands out pieces of it: a **buffer pool**.

The judge drives your pool with long sequences of operations. Between operations it launches kernels of its own that write a recognizable pattern into every block you return and later check that the pattern is still intact. If two live blocks overlap, or a block is reused while it is live, a pattern gets corrupted and you get **Wrong Answer**.

## API
```cpp
struct BufferPool;                          // you define it: whatever state the pool needs (host-side data structures)

// capacity_bytes is a multiple of 256, 256 <= capacity_bytes <= 256 MiB.
// Creates a pool that can hand out at most capacity_bytes of DEVICE memory in total.
BufferPool* pool_create(size_t capacity_bytes);

// Returns a DEVICE pointer to a block of at least `bytes` bytes (1 <= bytes), 256-byte aligned, that is disjoint from
// every other live block of any pool. Returns nullptr if the pool has no free block that large.
// A request takes ceil(bytes / 256) units of 256 bytes. The block's contents are unspecified.
void* pool_alloc(BufferPool* pool, size_t bytes);

// Gives a block back. `ptr` is a value previously returned by pool_alloc(pool, ...) and not yet freed (nullptr is ignored).
// The memory may be returned by the very next pool_alloc. Adjacent free memory must be usable as one block.
void pool_free(BufferPool* pool, void* ptr);

// Releases everything the pool owns. Blocks that are still live are simply gone; the caller does not free them first.
void pool_destroy(BufferPool* pool);
```
All four functions have C++ linkage and are called from one host thread. Several pools can exist at the same time. The kernels the judge launches use the default stream and the judge synchronizes with the device when it needs to; you do not have to launch anything yourself.

## Requirements
### Functional
- Every non-null pointer is 256-byte aligned, points into your pool's device memory, and `[ptr, ptr + bytes)` is disjoint from all other live blocks.
- `pool_alloc` returns `nullptr` when there is no free run of `ceil(bytes / 256)` contiguous units, and **only** then: the judge's sequences never ask for more than a first-fit allocator that merges free neighbours could serve (live data stays below about 40% of the capacity in the random tests), but they do fill a pool completely, free everything in a shuffled order, and expect the whole capacity to be available again as **one** block.
- A freed block can be handed out again immediately, also to a request of a different size.
- `pool_destroy` leaves no device memory behind, also when blocks are still live.

### Non-functional
- Judge-enforced budget (see the resources card):
  - at most **4** `cudaMalloc`-family calls in total over the whole sequence (thousands of allocations and frees per run),
  - peak device memory at most the sum of the pool capacities plus 1 MB,
  - at most 64 KB of host-to-device or device-to-host traffic (the bookkeeping does not belong on the GPU),
  - no device memory left allocated after the last `pool_destroy` (a leak is its own verdict).
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on one sequence of 40,000 allocations and frees on a 128 MiB pool with about 8,000 live blocks, including `pool_create` and `pool_destroy`.

## Example
```
pool_create(1024)                 -> pool P
alloc #0 (256 bytes)              -> block (aligned)
alloc #1 (256 bytes)              -> block
alloc #2 (512 bytes)              -> block      the pool is full now
alloc #3 (1 byte)                 -> nullptr
verify                            (the judge checks the patterns in #0, #1, #2)
free #1
alloc #3 (200 bytes)              -> block      the 256 bytes of #1 are available again
verify, free #0, #2, #3, pool_destroy(P)

pool_create(256)                  -> pool Q     (second example)
alloc #0 (1 byte)                 -> block      takes the one unit of Q
alloc #1 (1 byte)                 -> nullptr
free #0
alloc #1 (256 bytes)              -> block
pool_destroy(Q)
```

## Constraints
- 256 ≤ capacity_bytes ≤ 268,435,456 (multiple of 256)
- 1 ≤ bytes ≤ capacity_bytes
- At most 100,000 operations per sequence, at most 20,000 blocks live at once
