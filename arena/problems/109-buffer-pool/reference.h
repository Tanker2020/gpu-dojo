// Host reference for 109: a first-fit pool over 256-byte units with an address-ordered free list and coalescing.
// The test driver uses it (1) to build op sequences in which every allocation can really be satisfied by a
// first-fit-with-coalescing allocator, and (2) to know how many bytes are live. API mirrors the GPU one with
// offsets (in bytes, from the start of the pool) instead of device pointers; -1 means "out of memory".
#include <cstddef>
#include <map>
struct RefPool {
    size_t units;                           // pool size in 256-byte units
    std::map<size_t, size_t> free_;         // start unit -> length in units (never two adjacent entries)
    std::map<size_t, size_t> live_;         // start unit -> length in units
    size_t live_units = 0;
    explicit RefPool(size_t capacity_bytes) : units(capacity_bytes / 256) { if (units) free_[0] = units; }
    static size_t need(size_t bytes) { return (bytes + 255) / 256; }
    long long alloc(size_t bytes) {
        size_t u = need(bytes);
        if (u == 0) return -1;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second < u) continue;
            size_t s = it->first, len = it->second;
            free_.erase(it);
            if (len > u) free_[s + u] = len - u;
            live_[s] = u; live_units += u;
            return (long long)(s * 256);
        }
        return -1;
    }
    void free(long long off) {
        auto it = live_.find((size_t)off / 256);
        if (it == live_.end()) return;
        size_t s = it->first, u = it->second;
        live_.erase(it); live_units -= u;
        auto nx = free_.lower_bound(s);
        if (nx != free_.end() && s + u == nx->first) { u += nx->second; nx = free_.erase(nx); }
        if (nx != free_.begin()) {
            auto pv = std::prev(nx);
            if (pv->first + pv->second == s) { s = pv->first; u += pv->second; free_.erase(pv); }
        }
        free_[s] = u;
    }
};
