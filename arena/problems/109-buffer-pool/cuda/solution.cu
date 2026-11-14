#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <unordered_map>

// One cudaMalloc for the whole pool; all bookkeeping lives on the HOST (the GPU never needs to know where the blocks are).
// Free space is tracked twice: by address (to merge neighbours when a block is freed) and by (size, address)
// (to find the smallest block that fits, "best fit", in O(log n)).
struct BufferPool {
    char* base = nullptr;
    size_t units = 0;                                          // capacity in 256-byte units
    std::map<size_t, size_t> by_addr;                          // free blocks: start unit -> length (units)
    std::set<std::pair<size_t, size_t>> by_size;               // free blocks: (length, start)
    std::unordered_map<size_t, size_t> used;                   // live blocks: start unit -> length

    void add_free(size_t s, size_t n) { by_addr[s] = n; by_size.insert({n, s}); }
    void del_free(std::map<size_t, size_t>::iterator it) { by_size.erase({it->second, it->first}); by_addr.erase(it); }
};

BufferPool* pool_create(size_t capacity_bytes) {
    BufferPool* p = new BufferPool;
    p->units = capacity_bytes / 256;
    if (p->units) {
        cudaMalloc(&p->base, p->units * 256);                  // the only device allocation
        p->add_free(0, p->units);
    }
    return p;
}

void* pool_alloc(BufferPool* p, size_t bytes) {
    size_t u = (bytes + 255) / 256;
    if (u == 0) return nullptr;
    auto it = p->by_size.lower_bound({u, 0});                  // smallest free block with length >= u
    if (it == p->by_size.end()) return nullptr;
    size_t len = it->first, start = it->second;
    p->del_free(p->by_addr.find(start));
    if (len > u) p->add_free(start + u, len - u);              // the rest stays free
    p->used[start] = u;
    return p->base + start * 256;                              // base is 256-aligned, so is every block
}

void pool_free(BufferPool* p, void* ptr) {
    if (!ptr) return;
    size_t s = ((char*)ptr - p->base) / 256;
    auto u = p->used.find(s);
    if (u == p->used.end()) return;                            // not ours: ignore
    size_t n = u->second;
    p->used.erase(u);
    auto nx = p->by_addr.lower_bound(s);                       // merge with the free block that starts right after us
    if (nx != p->by_addr.end() && nx->first == s + n) { n += nx->second; p->del_free(nx); }
    nx = p->by_addr.lower_bound(s);                            // ... and with the one that ends right before us
    if (nx != p->by_addr.begin()) {
        auto pv = std::prev(nx);
        if (pv->first + pv->second == s) { s = pv->first; n += pv->second; p->del_free(pv); }
    }
    p->add_free(s, n);
}

void pool_destroy(BufferPool* p) {
    if (!p) return;
    if (p->base) cudaFree(p->base);
    delete p;
}
