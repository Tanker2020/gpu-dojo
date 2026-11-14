#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

// A hash map from uint32 keys to uint32 values that lives on the GPU. All arrays you receive are HOST pointers.
//
//   map_create(initial_capacity)        an empty map; initial_capacity (>= 1) is only a hint: the map must grow as needed.
//   map_insert(m, keys, values, n)      upsert n (key, value) pairs, in order: if a key occurs several times (in this batch
//                                       or earlier) the LAST value wins.
//   map_lookup(m, keys, n, values, found)
//                                       for every key: found[i] = 1 and values[i] = its value, or found[i] = 0 and
//                                       values[i] = 0 if the key is absent. Both output arrays have n entries.
//   map_erase(m, keys, n)               remove the keys (absent keys and repeated keys are fine).
//   map_size(m)                         the number of keys currently in the map.
//   map_destroy(m)
//
// Keys 0xFFFFFFFF and 0xFFFFFFFE are never used by the judge (you may use them as markers). 0 is a normal key.
// Budget: each key/value crosses PCIe once per call (never the whole table), bounded device memory, a bounded number of
// cudaMalloc calls even under heavy insert/erase churn.
struct Map {
    // TODO: table, capacity, counters ...
};

Map* map_create(int initial_capacity) {
    // TODO
    return new Map;
}

void map_insert(Map* m, const uint32_t* h_keys, const uint32_t* h_values, int n) {
    // TODO
}

void map_lookup(Map* m, const uint32_t* h_keys, int n, uint32_t* h_values, uint8_t* h_found) {
    // TODO
}

void map_erase(Map* m, const uint32_t* h_keys, int n) {
    // TODO
}

int map_size(Map* m) {
    // TODO
    return 0;
}

void map_destroy(Map* m) {
    delete m;
}
