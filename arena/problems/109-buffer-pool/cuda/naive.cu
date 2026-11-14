#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

// Design 1: also ONE cudaMalloc, but the bookkeeping is the first thing that comes to mind: a vector of blocks kept in
// address order, each marked free or used. Allocation scans from the front for the first free block that is large
// enough; freeing finds the block by scanning and merges with free neighbours. Correct, but every operation is O(number
// of blocks), and with thousands of live blocks that is the whole running time.
struct BufferPool {
    char* base = nullptr;
    struct Block { size_t start, len; bool is_free; };
    std::vector<Block> blocks;                                 // sorted by start, covers [0, units)
};

BufferPool* pool_create(size_t capacity_bytes) {
    BufferPool* p = new BufferPool;
    size_t units = capacity_bytes / 256;
    if (units) {
        cudaMalloc(&p->base, units * 256);
        p->blocks.push_back({0, units, true});
    }
    return p;
}

void* pool_alloc(BufferPool* p, size_t bytes) {
    size_t u = (bytes + 255) / 256;
    if (u == 0) return nullptr;
    for (size_t i = 0; i < p->blocks.size(); ++i) {
        BufferPool::Block b = p->blocks[i];
        if (!b.is_free || b.len < u) continue;
        p->blocks[i] = {b.start, u, false};
        if (b.len > u) p->blocks.insert(p->blocks.begin() + i + 1, {b.start + u, b.len - u, true});
        return p->base + b.start * 256;
    }
    return nullptr;
}

void pool_free(BufferPool* p, void* ptr) {
    if (!ptr) return;
    size_t s = ((char*)ptr - p->base) / 256;
    for (size_t i = 0; i < p->blocks.size(); ++i) {
        if (p->blocks[i].start != s || p->blocks[i].is_free) continue;
        p->blocks[i].is_free = true;
        if (i + 1 < p->blocks.size() && p->blocks[i + 1].is_free) {
            p->blocks[i].len += p->blocks[i + 1].len;
            p->blocks.erase(p->blocks.begin() + i + 1);
        }
        if (i > 0 && p->blocks[i - 1].is_free) {
            p->blocks[i - 1].len += p->blocks[i].len;
            p->blocks.erase(p->blocks.begin() + i);
        }
        return;
    }
}

void pool_destroy(BufferPool* p) {
    if (!p) return;
    if (p->base) cudaFree(p->base);
    delete p;
}
