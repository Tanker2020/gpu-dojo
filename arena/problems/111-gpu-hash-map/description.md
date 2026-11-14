You are building the lookup table of a recommendation service: 32-bit item ids map to 32-bit values (a row number, a version stamp, a bucket id). Updates and queries arrive in **batches** from host memory, sometimes millions of keys at a time, and the table must keep up, so it lives on the GPU: a **hash map**. The batches are plain host arrays; the judge compares every lookup with `std::unordered_map`.

Batches are not tidy. A key may appear many times in one insert batch (the last value must win, exactly as if the pairs were inserted one after the other), lookups ask for keys that were never inserted or were erased, a key may be erased and later inserted again, and the number of keys grows far beyond the capacity you were told at creation. The table must also survive a long life of inserts and erases without eating the whole GPU.

## API
```cpp
struct Map;                                    // you define it: the table and whatever bookkeeping you need

// initial_capacity >= 1 is only a hint for the expected number of keys. The map must grow without limit (up to the
// memory budget below) and must keep working for any sequence of calls.
Map* map_create(int initial_capacity);

// Upserts n pairs (h_keys[i], h_values[i]) in order. If a key occurs several times in the batch, or already exists, the LAST
// value wins. n may be 0. All arrays are HOST pointers (pageable memory) valid only during the call.
void map_insert(Map* m, const uint32_t* h_keys, const uint32_t* h_values, int n);

// For every i: if h_keys[i] is in the map, h_found[i] = 1 and h_values[i] = its value; otherwise h_found[i] = 0 and
// h_values[i] = 0. Both output arrays have n entries (HOST pointers). Synchronous: complete when the call returns.
void map_lookup(Map* m, const uint32_t* h_keys, int n, uint32_t* h_values, uint8_t* h_found);

// Removes the keys. Keys that are absent, and keys repeated in the batch, are fine.
void map_erase(Map* m, const uint32_t* h_keys, int n);

// The number of keys currently in the map.
int map_size(Map* m);

void map_destroy(Map* m);
```
All functions have C++ linkage and are called from one host thread, in any order; every call is complete (all effects visible to the next call) when it returns, except that `map_insert` and `map_erase` may finish their work asynchronously as long as the next call observes it. The keys `0xFFFFFFFF` and `0xFFFFFFFE` are never used by the judge (you may use them as markers). `0` is a normal key.

## Requirements
### Functional
- `map_lookup`, `map_size` and the effects of `map_insert`/`map_erase` must match a `std::unordered_map` in which the pairs of every insert batch are inserted sequentially.
- A lookup of an absent key returns `found = 0` and `value = 0`.
- Erasing and re-inserting a key works any number of times. After erasing keys, other keys that were inserted *behind* them in a probe sequence must still be found.

### Non-functional
- Judge-enforced budget (see the resources card), with `peak_live` = the most keys alive at any moment and `max_batch` = the largest `n` of any call:
  - host→device traffic at most the bytes of the batches you are given (`8` bytes per inserted pair, `4` per looked-up or erased key) plus 4 KB: **the table never travels back and forth**,
  - device→host traffic at most the bytes of the lookup results (`5` per key, `4` for `map_size`) plus 64 bytes per call plus 4 KB,
  - peak device memory at most `160 × (peak_live + max_batch) + 4 MB` bytes,
  - at most `16 + 4 × ceil(log2(peak_live + max_batch + 1))` device allocations over the whole run (also under endless insert/erase churn),
  - at most `3 × calls + 16` memcpy calls,
  - no device memory left allocated after `map_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on one sequence with 1.2 million inserts, about 5 million lookups, erases, re-inserts and an insert/erase churn, including `map_create` and `map_destroy`.

## Example
```
map_create(4)
insert(keys = [5, 7, 5], values = [10, 20, 30])
lookup([5, 7, 9])          -> found = [1, 1, 0], values = [30, 20, 0]       (5 occurs twice: the last value, 30, wins)
size()                     -> 2

map_create(4)              (second example)
insert([1, 2, 3], [100, 200, 300])
erase([2, 2, 9])           (2 is repeated, 9 was never inserted)
lookup([1, 2, 3])          -> found = [1, 0, 1], values = [100, 0, 300]
insert([2], [7])
lookup([2])                -> found = [1], values = [7]
size()                     -> 3
```

## Constraints
- 1 ≤ initial_capacity ≤ 1,000,000
- 0 ≤ n ≤ 4,000,000 per call
- At most 8,000,000 keys alive at once
- Keys are 32-bit, never `0xFFFFFFFF` or `0xFFFFFFFE`; values are arbitrary 32-bit numbers
