## Overview
A segmented scan runs a prefix sum that **restarts at every segment head**. It is the building block for per-row operations on ragged data: CSR matrices ([SpMV on CSR](#/arena/spmv-csr) can be written as a segmented sum), per-sequence cumulative sums for variable-length batches, and run-length decoding. The key insight is that a segmented scan is **an ordinary scan with a different associative operator**, so every technique from [Inclusive Prefix Sum](#/arena/prefix-sum) carries over. Represent a range as a pair `(f, s)`: `f` = "a head occurs somewhere in this range", `s` = the sum from the last head in the range to its end (the whole range's sum if there is no head). Two adjacent ranges `l` and `r` combine to

`(l.f | r.f,  r.f ? r.s : l.s + r.s)`

with identity `(0, 0)`: if the right range contains a head, nothing from the left can flow through it. The operator is associative (try the three-way case by hand), so the scan can be done in any tree shape.

What changes in the details: an element of a tile receives the carry from earlier tiles only if no head precedes it inside the tile, and an element at or after a thread's first head must not receive the carry from earlier threads. The tests are designed to make exactly these cases happen: heads at the first or the last element of every tile, a segment spanning dozens of tiles, a single segment (no heads), and every element its own segment.

## Approach 1: One thread per segment
### Intuition
Every thread sitting on a head walks forward until the next head, accumulating and writing. Very natural: segments are independent, and each is a sequential scan.

### Implementation
```include cuda/naive.cu
```

### Complexity
- Work `N`, traffic `9 * N` bytes, but the parallelism is the number of segments and the span is the **longest segment**. With random heads (mean length 128) the longest of 300,000 segments has ~1,500 elements, and the other threads of the warp wait for it; threads read with a stride; and a single segment of 40 million elements would run on ONE thread. The tests with one long segment finish only because they are sized for it.

## Approach 2: Reduce-then-scan with the pair operator
### Intuition
Same three kernels as the plain scan: (1) every tile is reduced to one pair, (2) ONE block scans the array of tile pairs with the segmented operator (tile `i` gets the sum flowing in from the left, which is 0 if a head intervenes), (3) every tile is re-scanned and the carry is added to the elements that precede the tile's first head. Inside a tile each thread scans 8 consecutive elements (restarting at heads), the thread pairs are scanned with `__shfl_up_sync` on both fields and a shared array of warp pairs.

### Implementation
```include cuda/alt_reduce_then_scan.cu
```

### Complexity
- Traffic: values read twice (+ flags twice), output written once: `13 * N` bytes. Three launches.

## Approach 3: Single pass with decoupled look-back
### Intuition
Same kernel structure as the plain look-back scan (ticket-ordered tiles, one 64-bit status word per tile with a state and a float), with the segmented operator plugged in, and one extra trick: a tile that **contains a head** already knows its final inclusive value (the sum since its last head does not depend on anything to its left), so it publishes `PREFIX` immediately, before looking back, and later tiles never have to wait for its own look-back. A tile without a head publishes `AGGREGATE`, looks back (stopping at the first `PREFIX` it sees, or after a tile that has a head), and publishes `PREFIX` itself. The local sums are tracked as `(f, s)` pairs and the per-thread carry is `ex.f ? ex.s : tile_carry + ex.s`: if a head exists earlier in the tile the tile's carry is irrelevant.

### Implementation
```include cuda/solution.cu
```

### Complexity
- Traffic `9 * N` bytes (4 value + 1 flag + 4 output): the minimum, one launch plus a small `cudaMemset`.

## Performance on your GPU
```perf-table
```
N = 40,000,000 values, a head with probability 1/128. The single-pass kernel takes 0.591 ms (609 GB/s counting 9 bytes per element, about 90% of the DRAM peak). Reduce-then-scan takes 1.039 ms (1.8 times slower), the cost of the second pass over the inputs. The one-thread-per-segment kernel takes 3.018 ms (5.1 times slower) even with these short segments; its time is set by the longest segment, so with fewer, longer segments it gets much worse.

## Common mistakes
- **Adding the carry to every element** of the thread/tile instead of only those before the first head: heads stop being barriers (*Wrong Answer*; the tile-boundary and random-head tests fail).
- **Using the plain `+` as the operator** (forgetting that a head in the right range resets the sum): the output is an ordinary prefix sum (*Wrong Answer*).
- **Publishing a tile that contains a head as a plain aggregate**: a later tile's look-back then keeps adding sums from before the head and never finds a stopping point (*Wrong Answer* or a hang, *Time Limit Exceeded*).
- **Mishandling the flag bytes**: `flags` is a byte array and any non-zero value is a head; treating it as 0/1 only or reading only part of the 8 bytes a thread owns loses heads (*Wrong Answer*). A head at index 0 is implicit and changes nothing (nothing precedes it).
- **Unguarded stores in the last, partial tile** (*Wrong Answer* from the harness's out-of-bounds canary, or *Memory Error*).
- **A missing `__syncthreads()`** between the per-warp pairs being written and read (*Race Detected* or *Wrong Answer*).
- **Stale scratch**: not clearing the look-back flags before every launch (*Wrong Answer* from the second test on).

## Going further
Replace the operator and you get other useful scans: segmented max for per-sequence running maxima, the linear-recurrence operator `(a, b) = (a1*a2, a2*b1 + b2)` for [Linear Recurrence](#/arena/linear-recurrence) and SSM scans like Mamba's, and run-length encoding/decoding. Libraries expose this as `DeviceScan::InclusiveScanByKey`. Segmented scans are also the data-parallel answer to the load-imbalance problem of [SpMV on CSR](#/arena/spmv-csr): instead of one thread or warp per row, split the nonzeros evenly and fix up the row boundaries with a segmented sum.
