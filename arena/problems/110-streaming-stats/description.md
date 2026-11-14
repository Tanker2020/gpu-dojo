You are building the GPU side of a metrics service. Sensors push **batches** of float readings; the dashboard polls two sets of statistics: over everything that was ever pushed, and over the most recent batches only (a sliding window). The batches arrive in host memory, there can be millions of values per second, and the dashboard asks only for five numbers, so the service must not keep (or re-send) the raw data: it keeps a small *state* on the device and updates it with every batch.

For a set of values `x_1 .. x_n` the five numbers are `count = n`, `mean`, `variance = Σ (x_i − mean)² / n` (the population variance), `min` and `max`. If the set is empty, all five numbers are `0`.

## API
```cpp
struct Stats;                                   // you define it: the accumulator's state (host and device)

// window: 1 <= window <= 1024. Creates an empty accumulator.
Stats* stats_create(int window);

// Adds one batch of n floats (0 <= n <= 4,194,304) from HOST memory (ordinary pageable memory, valid only during the
// call). A batch with n = 0 is allowed: it contains no values but still counts as one push for the window.
void stats_push(Stats* s, const float* h_batch, int n);

// Writes the statistics to two HOST arrays of 5 doubles each, in the order {count, mean, variance, min, max}:
//   all:    over every value ever pushed
//   recent: over the values of the last `window` pushes (fewer if there have been fewer pushes)
// Synchronous: both arrays are complete when the call returns.
void stats_query(Stats* s, double* all, double* recent);

// Releases everything.
void stats_destroy(Stats* s);
```
All functions have C++ linkage and are called from one host thread, in any order (any number of pushes between queries, queries without pushes, and so on). Several `Stats` objects can exist at once.

## Requirements
### Functional
- `count`, `min` and `max` must be exact (the inputs are floats, `min` and `max` are returned as doubles). `mean` must be within a relative error of `1e-9` (relative to `max(|mean|, std)`), and `variance` within `1e-8` relative. This is easy with doubles and a stable algorithm, and impossible with `float` accumulators or with the textbook formula `E[x²] − E[x]²` when the mean is much larger than the standard deviation (one test uses mean 100,000 and standard deviation 1).
- The window is over **pushes**, not over values: `window = 3` means the last 3 `stats_push` calls, whatever their sizes, empty ones included. When the largest value of an old batch leaves the window, `recent.max` must drop again.

### Non-functional
- Judge-enforced budget (see the resources card):
  - host→device traffic at most the bytes pushed plus 4 KB: **each value crosses PCIe once**, and the raw data is never sent again,
  - device→host traffic at most 96 bytes per push or query, plus 4 KB,
  - peak device memory at most `4 ×` the largest batch + 64 bytes per window slot + 1 MB: the raw data must not stay on the device either,
  - at most `8 + ceil(log2(largest batch + 1))` device allocations over the whole run (so the staging buffer for the batches must grow geometrically),
  - at most `2 × pushes + queries + 8` memcpy calls,
  - no device memory left allocated after `stats_destroy`.
- Only CUDA runtime + device code; no external libraries. The counters work by intercepting the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on one sequence of 10,000 pushes (mostly 64 to 4,096 values, 0.5% of 262,144 values) with a query every 10 pushes, including `stats_create` and `stats_destroy`. Per-call latency matters more than bandwidth here.

## Example
```
stats_create(window = 2)
push([1, 2, 3])
query   -> all    = {count 3, mean 2, variance 0.666667, min 1, max 3}
           recent = {count 3, mean 2, variance 0.666667, min 1, max 3}
push([4, 5])
push([10])
query   -> all    = {count 6, mean 4.166667, variance 8.472222, min 1, max 10}
           recent = {count 3, mean 6.333333, variance 6.888889, min 4, max 10}    (the last two pushes: [4, 5] and [10])

stats_create(window = 1)
push([])
query   -> all = recent = {0, 0, 0, 0, 0}
push([7])
push([-2, 2])
query   -> all    = {count 3, mean 2.333333, variance 13.555556, min -2, max 7}
           recent = {count 2, mean 0, variance 4, min -2, max 2}
```

## Constraints
- 1 ≤ window ≤ 1024
- 0 ≤ n ≤ 4,194,304
- Values are finite floats (no NaN, no infinity)
- At most 100,000 pushes and 100,000 queries per sequence
