#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// A device-memory pool. The judge calls these four functions (C++ linkage) in long sequences, interleaved with kernels
// of its own that write into the blocks you hand out.
//
//   pool_create(capacity_bytes)  create a pool that can hold `capacity_bytes` (a multiple of 256) of device memory.
//   pool_alloc(pool, bytes)      return a DEVICE pointer to a block of at least `bytes` bytes, 256-byte aligned,
//                                disjoint from every other live block; nullptr if no free block is large enough.
//   pool_free(pool, ptr)         give a block back (nullptr is ignored); it may be handed out again immediately.
//   pool_destroy(pool)           release everything the pool owns (blocks may still be live).
//
// Budget: at most 4 cudaMalloc calls in total. Think: cudaMalloc/cudaFree per request would cost far more than that.

struct BufferPool {
    // TODO: what must the pool remember?
};

BufferPool* pool_create(size_t capacity_bytes) {
    // TODO
    return new BufferPool;
}

void* pool_alloc(BufferPool* pool, size_t bytes) {
    // TODO
    return nullptr;
}

void pool_free(BufferPool* pool, void* ptr) {
    // TODO
}

void pool_destroy(BufferPool* pool) {
    // TODO
    delete pool;
}
