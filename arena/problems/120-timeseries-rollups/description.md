You are building the storage engine behind a monitoring dashboard: thousands of sensors report readings (a timestamp and a value) in **batches that arrive out of order**, and the dashboard asks questions like "for sensors 1,200 to 1,900 between 08:00 and 14:30, what is the count, the sum, the minimum and the maximum?". Hundreds of such queries arrive at once, over ranges that cover anything from a few cells to the whole history. The readings themselves are never needed again, only their aggregates, so the engine can *roll them up* as they arrive. The design question is the **device layout**: which aggregates to keep, in what order in memory, and how many of them a query has to touch.

Time is cut into **buckets** of fixed width, and dashboards ask for whole buckets (a query names its first and last bucket, not raw timestamps).

## API
```cpp
struct TS;                                     // you define it: the grid of aggregates and scratch buffers

// Time runs from 0 to num_buckets * bucket_width (exclusive); a reading at time t belongs to bucket t / bucket_width.
// Sensors are 0 .. num_sensors-1. num_sensors * num_buckets <= 16,000,000.
TS* ts_create(int num_sensors, int num_buckets, int bucket_width);

// n readings (sensor[i], time[i], value[i]) in ANY order; several readings may share a sensor and a time. HOST pointers valid only
// during the call. n may be 0. Readings always satisfy 0 <= sensor < num_sensors and 0 <= time < num_buckets * bucket_width.
void ts_ingest(TS* ts, const int* h_sensor, const int* h_time, const float* h_value, int n);

// q queries against everything ingested so far. Query i selects the readings of the sensors s_lo[i]..s_hi[i] AND of the buckets
// b_lo[i]..b_hi[i] (all four bounds inclusive, in range, lo <= hi) and returns
//     count[i] (int64), sum[i] (double), min[i] (float), max[i] (float)
// over them. If no reading is selected: count = 0, sum = 0, min = max = 0. All arrays are HOST arrays with q entries. Synchronous.
void ts_query(TS* ts, int q, const int* h_s_lo, const int* h_s_hi, const int* h_b_lo, const int* h_b_hi,
              long long* h_count, double* h_sum, float* h_min, float* h_max);

void ts_destroy(TS* ts);                       // frees everything
```
All functions have C++ linkage and are called from one host thread, in any order; a query always sees all earlier ingests.

## Requirements
### Functional
- Counts, sums, minima and maxima must be **exact**. Values are multiples of 1/16 of moderate magnitude, so every sum is exactly representable in a double, in any order; the judge compares with `==`. Sums can exceed 2^24 (a `float` accumulator is wrong).
- A query must cover precisely its sensors and its buckets, for every alignment of the bucket range, for ranges of one cell and of the whole grid, with readings sitting at the first and last timestamp of a bucket.
- Empty selections give zeros, also before anything was ingested; negative-only and positive-only data must give the right min and max.

### Non-functional
- Judge-enforced budget (see the resources card). With `grid_bytes` = `24 * num_sensors * num_buckets`, `max_batch` = the largest `n` or `q` of any call, `in_bytes` = `12` bytes per reading plus `16` per query, `out_bytes` = `24` per query:
  - host→device traffic at most `in_bytes + 4 KB`: **a reading crosses PCIe once**, and is not kept on the host,
  - device→host traffic at most `out_bytes + 4 KB`,
  - peak device memory at most `1.1 * grid_bytes + 64 * max_batch + 4 MB`,
  - at most `8 + 2 * ceil(log2(max_batch + 1))` device allocations (buffers grow geometrically, never one allocation per call),
  - at most `8 * calls + 16` memcpy calls,
  - no device memory left allocated after `ts_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on a dashboard workload: 2,000 sensors x 2,048 one-minute buckets (a 98 MB grid), 2 million readings, then 6,000 range queries of all shapes, then 1 million more readings and 6,000 more queries; `ts_create` and `ts_destroy` included.

## Example
```
ts_create(3 sensors, 4 buckets, width 10)                     (bucket b covers the times 10b .. 10b+9)
ingest([(s0, t5, 2), (s1, t12, -1), (s0, t7, 4), (s2, t39, 0.5), (s1, t15, 3)])
query(sensors 0..1, buckets 0..1)  -> count = 4, sum = 8,   min = -1,  max = 4
query(sensors 2..2, buckets 3..3)  -> count = 1, sum = 0.5, min = 0.5, max = 0.5
query(sensors 0..2, buckets 2..3)  -> count = 1, sum = 0.5, min = 0.5, max = 0.5
query(sensors 0..0, buckets 3..3)  -> count = 0, sum = 0,   min = 0,   max = 0

ts_create(2 sensors, 2 buckets, width 100)                    (second example: only negative values)
ingest([(s1, t150, -3), (s1, t199, -5)])
query(sensors 0..1, buckets 1..1)  -> count = 2, sum = -8, min = -5, max = -3
ingest([(s1, t120, -4), (s0, t99, 7)])
query(sensors 0..1, buckets 1..1)  -> count = 3, sum = -12, min = -5, max = -3
query(sensors 0..0, buckets 0..1)  -> count = 1, sum = 7, min = 7, max = 7
```

## Constraints
- 1 ≤ num_sensors, num_buckets and num_sensors * num_buckets ≤ 16,000,000
- 1 ≤ bucket_width ≤ 100,000 and num_buckets * bucket_width < 2^31
- 0 ≤ n ≤ 4,000,000 per ingest, 0 ≤ q ≤ 100,000 per query call
- Values are multiples of 1/16 with |value| ≤ 5000; at most 2^31 readings per cell
