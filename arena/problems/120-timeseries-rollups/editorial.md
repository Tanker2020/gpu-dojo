## Overview
A rollup engine trades storage for query time: aggregates are maintained **as the data arrives**, and a query combines pre-aggregated cells instead of scanning readings. The interesting design choices are which aggregates to keep, in what layout, and at how many levels of granularity. This solution keeps a dense grid of cells (sensor x bucket) and, on top of it, a coarser grid (sensor x group of 32 buckets), updating both at ingest, so that a query over a long time range touches a few dozen cells per sensor instead of thousands.

## Clarifying the requirements
- *Access pattern:* write-heavy batches of unordered readings (hundreds of thousands at a time) and read-heavy batches of range queries (thousands), alternating. Queries are rectangles in the (sensor, bucket) plane, of any shape: one cell, one sensor over all time, all sensors in a bucket, the whole grid.
- *What dominates cost?* Ingest is an atomic scatter: a reading costs 4 atomics per level (count, sum, min, max) on a random cell, about 1.6 G readings per second on this GPU (0.32 ms for 500,000). A query costs the number of cells it touches times 24 bytes. With a single level, a rectangle of 700 sensors x 700 buckets is 490,000 cells (11.8 MB); that, not the arithmetic, is the cost.
- *Which limits bind?* `h2d <= 12 B per reading + 16 B per query`: readings are aggregated and dropped, never mirrored on the host. `peak <= 1.1 x grid + 64 B x batch + 4 MB`: the whole device state is the grid, so a second level is only allowed to add 10% (1/32 here: 3%) and "store every reading, scan on query" does not fit. `allocations <= 8 + 2 log2(batch)`: staging buffers grow geometrically, nothing is allocated per call.
- *Semantics the tests pin down:* exactness (values are multiples of 1/16, so a double sum is exact and the order of the atomics cannot matter; a float sum loses bits above 2^24 and fails the "large sums" test), min/max for negative-only and positive-only data (the initial values must not win), empty cells that must not contribute their sentinels, empty selections that return zeros, the bucket arithmetic at `time = k W - 1` and `k W`, every alignment of a range against the coarse groups (the exhaustive test queries all 8,515 ranges of a 130-bucket grid), and queries issued between ingests (the coarse level must be updated eagerly).

## Design 1: one level of cells, scan the rectangle
```include cuda/naive.cu
```
A cell is `{double sum; uint count, min, max}` (24 bytes, with min and max stored as order-preserving unsigned integers so `atomicMin`/`atomicMax` work on floats: negative floats have all bits flipped, non-negative ones get the sign bit set). Ingest is one thread per reading with four atomics. A query is one block that walks every cell of its rectangle, merging `(count, sum, min, max)` with warp shuffles and a final shared-memory step. It is exact, inside every limit, and costs `area` per query.

## Design 2: two levels, ingest updates both, queries stitch cells together
```include cuda/solution.cu
```
- **Layout:** level 0 is `cell[sensor * num_buckets + bucket]`; level 1 is `cell1[sensor * ceil(num_buckets / 32) + bucket / 32]`. Both are row-major by sensor so the cells a query needs from one sensor are consecutive in memory (coalesced warp reads).
- **Ingest:** one thread per reading computes `bucket = time / width`, then does the four atomics on its level-0 cell **and** on its level-1 cell. The batch can be in any order; any number of threads may hit the same cell (the "hot cell" test puts 150,000 readings into three cells; double `atomicAdd` is native since sm_60).
- **Query:** one block per query, one warp per sensor (the warps of the block take sensors `lo, lo+8, ...`). For a bucket range `[b0, b1]` the groups `[ceil(b0/32), floor((b1+1)/32))` are fully inside it. The warp's lanes stride over three consecutive pieces: the fine cells before the first full group, the coarse cells of the full groups, the fine cells after the last full group. That is at most 31 + 31 + (num_buckets / 32) cells per sensor, instead of up to `num_buckets`. If the range contains no full group, the fine cells are scanned directly. Each lane merges into registers; a warp shuffle reduction and a shared-memory step produce the result; an empty selection returns zeros (the count tells).
- **Host side:** queries are uploaded as one packed array of `4 q` ints, results come back as one array of structs, both in preallocated buffers that grow geometrically.

## Resource & performance analysis
```perf-table
```
Measured on the benchmark (2,000 x 2,048 grid = 98 MB, 3 million readings, 12,000 queries): Design 2 takes about **14 ms**, Design 1 about **92 ms** (6.6x slower). GPU time of Design 2: the query kernel takes **0.71 ms per batch of 1,200 queries** (0.6 us per query), ingest 0.32 ms per 500,000 readings, the grid initialisation 0.07 ms; the rest is the upload of 36 MB of readings (2 ms at 17.9 GB/s). Design 1's query kernel takes **8.9 ms per batch** (12x longer): each query reads on average several MB of cells. The resources card: both designs allocate the grid once (98 MB; Design 2 adds 3%: peak 107 MB against 104 MB) and a few geometrically grown staging buffers (7 and 6 allocations), upload exactly the readings and queries, and download 24 bytes per query.

## Trade-offs and alternatives
- **More levels.** A third level (groups of 1,024 buckets) cuts the per-sensor cost further for very long ranges, and the same trick over the *sensor* axis (a hierarchy of sensor groups) helps wide sensor ranges; the price is more atomics at ingest (4 per level) and more memory. The classical structure is a quad/segment tree or a sparse table.
- **Prefix sums** give O(1) rectangle queries for count and sum (subtract four corners), but not for min/max, and they must be rebuilt after each ingest, which suits read-mostly data only.
- **Sparse data.** The dense grid needs `sensors x buckets` cells even when most are empty; a hash map from `(sensor, bucket)` to a cell (problem 111) or per-sensor sorted segments with an index handles very sparse data and unbounded time.
- **Late data and compaction.** Real systems keep raw readings for recent time and roll up older buckets, and downsample (1 minute -> 1 hour -> 1 day) as data ages.
- **Atomic contention.** One very hot cell serialises its atomics; aggregating inside the block first (shared memory, or sorting the batch by cell) removes it.
- **Floating-point sums.** The order of the double additions varies from run to run; the judge's inputs are exactly representable, real data is not, and a deterministic reduction (sort by cell, then segmented sum) is needed for reproducible results.

## Common mistakes
- A `float` accumulator for the sum: **Wrong Answer** in the large-sums test (`sum=1600016312, expected 1600015426`).
- Min and max compared as raw float bits, or the min starting at 0: **Wrong Answer** on negative data (`min=2 max=-1`) / positive data (`min=0`).
- Overwriting a cell instead of accumulating: **Wrong Answer** from Example 1.
- Not updating the coarse level at ingest, or rounding the first full group down instead of up, or an off-by-one at the end of the range: **Wrong Answer** in the exhaustive-ranges test (`got count=0 ... expected count=383`).
- Rounding the bucket (`(time + width - 1) / width`) instead of the floor: **Wrong Answer** at the bucket boundaries.
- Returning the sentinels of an empty selection (`min = nan`): **Wrong Answer**.
- Keeping the readings on the host and re-sending them for queries: **Resource Limit Exceeded** (`h2d_bytes`); allocating scratch in each call: **Resource Limit Exceeded** (`allocations`).
- Forgetting to free the coarse level in `ts_destroy`: **Memory Leak**.

## Going further
Read about time-series databases (Gorilla, InfluxDB's TSM, Druid's rollup), about the segment tree and sparse table for range min/max, and about OLAP cubes and "pre-aggregation" in analytical engines; on the GPU side, look at how data-cube engines such as Kinetica or HeavyDB lay out columns for such scans.
