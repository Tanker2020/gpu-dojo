#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <algorithm>

// Open addressing with linear probing on the device. Keys 0xFFFFFFFF (EMPTY) and 0xFFFFFFFE (TOMB, a deleted entry)
// are reserved. Everything the map needs lives on the GPU: the table, a per-slot "winner" array used to resolve duplicate
// keys inside one batch, two counters, and a staging buffer for the batch arguments. The host only keeps an UPPER BOUND of
// the occupied slots and asks the device for the exact numbers when it is about to matter.
enum : uint32_t { EMPTY = 0xFFFFFFFFu, TOMB = 0xFFFFFFFEu };
struct Entry { uint32_t key, val; };

__host__ __device__ inline uint32_t hash32(uint32_t x) {           // murmur3 finalizer: spreads patterns like k * 65536
    x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16;
    return x;
}

// cnt[0] = occupied slots (live + tombstones), cnt[1] = live keys. Warp-aggregated so a million inserts do not
// serialize on one address.
__device__ inline void add_counts(unsigned* cnt, bool claimed) {
    unsigned b = __ballot_sync(0xffffffffu, claimed);
    if ((threadIdx.x & 31) == 0 && b) { unsigned c = __popc(b); atomicAdd(&cnt[0], c); atomicAdd(&cnt[1], c); }
}

// Pass 1: find (or claim) the slot of each key, remember it, and record the highest batch index that targets the slot.
__global__ void k_claim(Entry* tab, uint32_t* win, uint32_t mask, const uint32_t* keys, int n, uint32_t* slots, unsigned* cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool claimed = false;
    if (i < n) {
        uint32_t k = keys[i], s = hash32(k) & mask;
        for (;;) {
            uint32_t cur = tab[s].key;
            if (cur == k) break;
            if (cur == EMPTY) {
                uint32_t old = atomicCAS(&tab[s].key, EMPTY, k);
                if (old == EMPTY) { claimed = true; break; }
                if (old == k) break;                                 // another thread of this batch inserted the same key
            }
            s = (s + 1) & mask;                                      // occupied by another key, or a tombstone: keep probing
        }
        slots[i] = s;
        atomicMax(&win[s], (uint32_t)i + 1);
    }
    add_counts(cnt, claimed);
}
// Pass 2: only the winner (the LAST occurrence in the batch) writes its value. Pass 3: reset the winner marks.
__global__ void k_write(Entry* tab, const uint32_t* win, const uint32_t* vals, const uint32_t* slots, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && win[slots[i]] == (uint32_t)i + 1) tab[slots[i]].val = vals[i];
}
__global__ void k_reset(uint32_t* win, const uint32_t* slots, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) win[slots[i]] = 0;
}
__global__ void k_lookup(const Entry* tab, uint32_t mask, const uint32_t* keys, int n, uint32_t* out_vals, uint8_t* out_found) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t k = keys[i], s = hash32(k) & mask, v = 0;
    uint8_t f = 0;
    for (uint32_t p = 0; p <= mask; ++p) {
        Entry e = tab[s];
        if (e.key == k) { v = e.val; f = 1; break; }
        if (e.key == EMPTY) break;                                   // end of the chain; a TOMB does NOT end it
        s = (s + 1) & mask;
    }
    out_vals[i] = v; out_found[i] = f;
}
__global__ void k_erase(Entry* tab, uint32_t mask, const uint32_t* keys, int n, unsigned* cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t k = keys[i], s = hash32(k) & mask;
    for (uint32_t p = 0; p <= mask; ++p) {
        uint32_t cur = tab[s].key;
        if (cur == k) { if (atomicCAS(&tab[s].key, k, TOMB) == k) atomicSub(&cnt[1], 1u); break; }
        if (cur == EMPTY) break;
        s = (s + 1) & mask;
    }
}
// Rebuild: move every live entry of the old table into a fresh one (no tombstones, new capacity), all on the device.
__global__ void k_rehash(const Entry* old_tab, uint32_t old_cap, Entry* new_tab, uint32_t new_mask, unsigned* cnt) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    bool claimed = false;
    if (i < old_cap) {
        Entry e = old_tab[i];
        if (e.key < TOMB) {
            uint32_t s = hash32(e.key) & new_mask;
            for (;;) {
                if (atomicCAS(&new_tab[s].key, EMPTY, e.key) == EMPTY) { new_tab[s].val = e.val; claimed = true; break; }
                s = (s + 1) & new_mask;
            }
        }
    }
    add_counts(cnt, claimed);
}

struct Map {
    uint32_t cap = 0, mask = 0;
    Entry* tab = nullptr; uint32_t* win = nullptr;                   // the table and its winner marks (12 bytes per slot)
    Entry* tab2 = nullptr; uint32_t* win2 = nullptr; uint32_t cap2 = 0;   // spare table of the same size (ping-pong for cleanups)
    unsigned* cnt = nullptr;                                         // device counters {occupied, live}
    long long est_used = 0;                                          // upper bound of occupied slots, kept on the host
    char* stage = nullptr; size_t stage_cap = 0;                     // staging buffer: keys | values | slots, `stage_cap` elements each
};

static uint32_t next_pow2(uint64_t x) { uint64_t p = 16; while (p < x) p <<= 1; return (uint32_t)p; }
static void alloc_table(Entry** t, uint32_t** w, uint32_t cap) {
    cudaMalloc(t, (size_t)cap * sizeof(Entry)); cudaMalloc(w, (size_t)cap * sizeof(uint32_t));
    cudaMemset(*t, 0xFF, (size_t)cap * sizeof(Entry));               // every key = EMPTY
    cudaMemset(*w, 0, (size_t)cap * sizeof(uint32_t));
}

Map* map_create(int initial_capacity) {
    Map* m = new Map;
    m->cap = next_pow2(4ull * std::max(initial_capacity, 1)); m->mask = m->cap - 1;
    alloc_table(&m->tab, &m->win, m->cap);
    cudaMalloc(&m->cnt, 2 * sizeof(unsigned));
    cudaMemset(m->cnt, 0, 2 * sizeof(unsigned));
    return m;
}

static void rebuild(Map* m, uint32_t newcap) {
    if (m->tab2 && m->cap2 != newcap) { cudaFree(m->tab2); cudaFree(m->win2); m->tab2 = nullptr; m->win2 = nullptr; m->cap2 = 0; }
    Entry* nt; uint32_t* nw;
    if (m->tab2) { nt = m->tab2; nw = m->win2; m->tab2 = nullptr; m->win2 = nullptr; cudaMemset(nt, 0xFF, (size_t)newcap * sizeof(Entry)); cudaMemset(nw, 0, (size_t)newcap * sizeof(uint32_t)); }
    else alloc_table(&nt, &nw, newcap);
    cudaMemset(m->cnt, 0, 2 * sizeof(unsigned));
    k_rehash<<<(m->cap + 255) / 256, 256>>>(m->tab, m->cap, nt, newcap - 1, m->cnt);
    if (newcap == m->cap) { m->tab2 = m->tab; m->win2 = m->win; m->cap2 = m->cap; }   // same size (tombstone cleanup): keep the old table as the spare
    else { cudaFree(m->tab); cudaFree(m->win); }                                       // growth: release it (cudaFree waits for the rehash)
    m->tab = nt; m->win = nw; m->cap = newcap; m->mask = newcap - 1;
}

// Make room for n more keys (worst case: all are new). Only asks the device for the true counts when the host-side upper bound says it may be necessary.
static void ensure_room(Map* m, int n) {
    if ((m->est_used + n) * 2 <= (long long)m->cap) return;
    unsigned h[2];
    cudaMemcpy(h, m->cnt, sizeof h, cudaMemcpyDeviceToHost);
    m->est_used = h[0];
    if ((m->est_used + n) * 2 <= (long long)m->cap) return;
    uint32_t newcap = std::max(m->cap, next_pow2(4ull * ((unsigned long long)h[1] + n)));   // load <= 25% after the rebuild; never shrink
    rebuild(m, newcap);
    m->est_used = h[1];
}

static void ensure_stage(Map* m, int n) {
    if ((size_t)n <= m->stage_cap) return;
    size_t nc = std::max<size_t>({(size_t)n, m->stage_cap * 2, 4096});
    if (m->stage) cudaFree(m->stage);
    cudaMalloc(&m->stage, nc * 12);
    m->stage_cap = nc;
}
#define STG_KEYS(m) ((uint32_t*)(m)->stage)
#define STG_VALS(m) ((uint32_t*)((m)->stage + (m)->stage_cap * 4))
#define STG_SLOTS(m) ((uint32_t*)((m)->stage + (m)->stage_cap * 8))

void map_insert(Map* m, const uint32_t* h_keys, const uint32_t* h_values, int n) {
    if (n <= 0) return;
    ensure_stage(m, n);
    cudaMemcpyAsync(STG_KEYS(m), h_keys, (size_t)n * 4, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(STG_VALS(m), h_values, (size_t)n * 4, cudaMemcpyHostToDevice);
    ensure_room(m, n);
    int blocks = (n + 255) / 256;
    k_claim<<<blocks, 256>>>(m->tab, m->win, m->mask, STG_KEYS(m), n, STG_SLOTS(m), m->cnt);
    k_write<<<blocks, 256>>>(m->tab, m->win, STG_VALS(m), STG_SLOTS(m), n);
    k_reset<<<blocks, 256>>>(m->win, STG_SLOTS(m), n);
    m->est_used += n;
}

void map_lookup(Map* m, const uint32_t* h_keys, int n, uint32_t* h_values, uint8_t* h_found) {
    if (n <= 0) return;
    ensure_stage(m, n);
    cudaMemcpyAsync(STG_KEYS(m), h_keys, (size_t)n * 4, cudaMemcpyHostToDevice);
    k_lookup<<<(n + 255) / 256, 256>>>(m->tab, m->mask, STG_KEYS(m), n, STG_VALS(m), (uint8_t*)STG_SLOTS(m));
    cudaMemcpy(h_values, STG_VALS(m), (size_t)n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_found, STG_SLOTS(m), (size_t)n, cudaMemcpyDeviceToHost);
}

void map_erase(Map* m, const uint32_t* h_keys, int n) {
    if (n <= 0) return;
    ensure_stage(m, n);
    cudaMemcpyAsync(STG_KEYS(m), h_keys, (size_t)n * 4, cudaMemcpyHostToDevice);
    k_erase<<<(n + 255) / 256, 256>>>(m->tab, m->mask, STG_KEYS(m), n, m->cnt);
}

int map_size(Map* m) {
    unsigned h[2];
    cudaMemcpy(h, m->cnt, sizeof h, cudaMemcpyDeviceToHost);
    return (int)h[1];
}

void map_destroy(Map* m) {
    if (!m) return;
    cudaFree(m->tab); cudaFree(m->win); cudaFree(m->cnt);
    if (m->tab2) { cudaFree(m->tab2); cudaFree(m->win2); }
    if (m->stage) cudaFree(m->stage);
    delete m;
}
