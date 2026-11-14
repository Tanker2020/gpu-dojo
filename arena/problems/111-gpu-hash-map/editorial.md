## Overview
A GPU hash map is easy to describe (open addressing with `atomicCAS`) and hard to get *right as a service*. The kernels are short. The difficulty is everything around them: **duplicate keys inside one batch** (the last one must win, but threads run in no order), **deletion** (a deleted entry cannot become an empty slot, or chains break), **growth and cleanup** (the table must get bigger as keys arrive and must not rot as keys come and go), and **doing all of that without moving the table across PCIe**. The design below keeps the table, its metadata and the rebuilds entirely on the device. The host keeps only an upper bound, and the device keeps exact counters.

## Clarifying the requirements
- *Access pattern:* batches of up to millions of keys, three kinds of operation, random keys (no locality), any interleaving. The expensive thing per key is one or two random 8-byte accesses in device memory, so a batch of a million keys costs a fraction of a millisecond on the GPU. What costs more is everything the *host* does per key.
- *What dominates cost?* Per key, PCIe: 4 to 8 bytes in (and 5 out for a lookup) at 17.9 GB/s up / 17.3 GB/s down (measured, pageable) is about 0.5 ns per key, comparable to the GPU work itself. A host-side hash map costs far more: I measured **9.2 ms to deduplicate 200,000 pairs with `std::unordered_map`** (about 46 ns per pair), 20x the transfer time.
- *Which limits bind?* `h2d` is at most the batch bytes, `d2h` at most the lookup results: so the table cannot be copied to the host to be resized or counted. Peak memory is `160 B x (live + batch)`: the table (12 bytes per slot at load factor at most 50%, so at most 24 to 96 bytes per key depending on where it sits between rebuilds) plus the old table while growing. `allocations` is `16 + 4 log2(...)`: growth by doubling is fine, one allocation per call is not, and a rebuild that allocates a new table every time would blow the budget during churn.
- *Semantics that the tests pin down:* last-one-wins within a batch, key `0` is a real key, an absent key returns `(0, 0)`, erase of absent or repeated keys is fine, and `map_size` is exact (it finds duplicate entries for one key).

## Design 1: dedup on the host, upload unique keys, one kernel
```include cuda/naive.cu
```
The table is a GPU open-addressing table with tombstones (the same lookup, erase and rebuild kernels as Design 2). The straightforward way to handle "last one wins" is to remove duplicates *before* the GPU sees them: a `std::unordered_map` from key to its last value, then upload the unique pairs, and the insert kernel can write values without caring about order. Every call is also synchronous, and the exact occupancy counters are read back before every insert. It is correct and inside every limit, but the host does the work of a hash map for every inserted key.

## Design 2: resolve duplicates on the device, host keeps only an upper bound
```include cuda/solution.cu
```
- **Table:** `Entry{key, value}` (8 bytes) per slot with `key = 0xFFFFFFFF` meaning EMPTY and `0xFFFFFFFE` meaning TOMB, a hash that mixes all 32 bits (the murmur3 finalizer: keys that are multiples of 65,536 would all collide under `key & mask`), linear probing, capacity a power of two, load at most 50% (25% right after a rebuild).
- **Insert in three tiny kernels.** `k_claim`: each thread finds the slot of its key, claiming an EMPTY slot with `atomicCAS` (threads with the same key all end up at the same slot) and doing `atomicMax(win[slot], i + 1)`. `k_write`: only the thread whose index is the maximum, i.e. the **last occurrence in the batch**, writes its value. `k_reset`: clears the marks (each thread clears its own slot, so there is no O(capacity) memset per call). No sorting, no host involvement, deterministic result.
- **Lookup** probes until the key or an EMPTY slot; it walks **through** tombstones. **Erase** swaps the key for TOMB with `atomicCAS` (one of repeated keys wins; the live counter is decremented once).
- **Counters** (`occupied` = live + tombstones, `live`) are updated with warp-aggregated atomics. The host keeps `est_used`, an upper bound (each insert adds its whole `n`), and **only reads the exact counters when the bound says a rebuild may be needed**. A batch of repeated upserts of the same keys therefore costs one 8-byte read, not a rebuild.
- **Rebuild** (`k_rehash`): every live entry of the old table is re-inserted into a fresh table, on the device. If the target capacity is larger the old table is freed (growth, sized to 4x the live keys, never shrinking); if it is the same capacity (tombstone cleanup) the old table becomes the **spare** and the next cleanup reuses it: **ping-pong buffers**, so endless churn allocates nothing. The measured churn test (300 rounds of 1,000 erases and 1,000 inserts) uses 6 allocations and 147 KB of device memory in total.
- **Staging buffer** for the batch arguments grows geometrically (one `cudaMalloc` holding keys, values and slots).
- Inserts and erases are asynchronous (`cudaMemcpyAsync` from pageable memory returns once the data is staged), so the host can prepare the next batch while the GPU works; lookups must wait for their results.

## Resource & performance analysis
Measured end to end on the benchmark sequence (1.2 million inserts, about 5 million lookups, erases, re-inserts and 40 churn rounds):
```perf-table
```
Design 2 takes about **14 ms**, Design 1 about **116 ms** (8x slower). Design 1's time is almost entirely the host-side deduplication: the sequence inserts about 2.5 million pairs and the unordered_map costs roughly 46 ns each, i.e. about 115 ms. The resources card for Design 2 on this test: 45 MB up (exactly the batch bytes), 26 MB down (exactly the lookup results), 11 allocations, 156 MB peak device memory for about 2 million live keys (the table is 12 bytes per slot, 2^23 slots at that size, plus the old table during the last growth), 0 bytes leaked. For the 300,000-key growth test the peak is 32 MB and 13 allocations.

## Trade-offs and alternatives
- **Sort-based batch insert:** radix-sort the batch by key (stable, so ties keep batch order), keep the last of each run, then insert. Deterministic and good for huge batches, but needs a sort per batch and temporary memory; the winner-mark approach needs 4 bytes per slot and no sort.
- **Cuckoo hashing** gives a bounded number of probes for lookups (2 to 3), at the price of a more complex insert (displacement chains, rebuild on failure); good when lookups dominate.
- **Tombstone reuse on insert:** an insert may claim the first tombstone it passes, but only after it knows the key is not further down the chain. The tempting shortcut (claim the first TOMB or EMPTY) creates duplicate entries for one key, which resurface after an erase (`map_size() = 20021, expected 20000` in the probing test).
- **Robin Hood or bucketed layouts (one warp per bucket of 32 slots)** make probes coalesced and are what production GPU hash maps (cuCollections, WarpCore) do.
- **Fixed capacity** is what many GPU maps do (resizing is hard on a GPU). This problem forces growth because real services do not know their size.

## Common mistakes
- Stopping a lookup at a tombstone: **Wrong Answer** (`key 2 -> found=0, expected found=1`).
- Using key `0` (or any real key) as the EMPTY marker: **Wrong Answer** (`key 0 -> found=1 value=0` on a map that never contained it).
- Letting all threads write their value ("some thread wins"): **Wrong Answer**, the first duplicate (not the last) survives.
- Claiming the first tombstone on insert without checking the rest of the chain: **Wrong Answer** (`map_size()` too large, lookups returning stale values after an erase).
- Never growing, or growing only when *live* keys exceed the capacity: probes loop forever or silently stop, **Wrong Answer** or **Time Limit Exceeded**.
- Growing when tombstones fill the table but never cleaning them (the table just gets bigger forever): **Resource Limit Exceeded** (`device_bytes_peak = 9.05 MB, but at most 4.31 MB` in the churn test).
- Copying the table to the host to count or to rehash: **Resource Limit Exceeded** (d2h bytes), also very slow.
- Allocating the staging buffers per call: **Resource Limit Exceeded** (`allocations = 812`).
- Forgetting to free the spare table or the staging buffer in `map_destroy`: **Memory Leak**.

## Going further
Look at cuCollections' `static_map` / `dynamic_map`, WarpCore, and the "SlabHash" paper for dynamic GPU hash tables; the CPU counterparts are Swiss tables and Robin Hood hashing. The winner-mark trick (an `atomicMax` of the thread index followed by a conditional write) is a general way to get *deterministic* "last writer wins" semantics out of an unordered parallel scatter.
