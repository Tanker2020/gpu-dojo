A telemetry service keeps its raw samples in a huge pinned host buffer, far bigger than the GPU's memory budget for this job. Every few minutes it needs a summary of the whole buffer: the **sum**, the **minimum**, the **maximum**, and a **256-bin histogram**. You have a hard device-memory budget of **128 MB** and the buffer is up to 2 GiB, so the data has to *stream through* the GPU in chunks while a few running totals stay resident.

All values are floats in `[0, 1]`. The histogram bin of `x` is `min(255, (int)(x * 256))`, so `1.0` falls into bin 255 and every value `k/256` falls into bin `k`.

## API
```cpp
// h_data: HOST pointer to PINNED memory (allocated with cudaMallocHost by the caller), n floats in [0, 1], read-only.
// h_sum: 1 double; h_min, h_max: 1 float each; h_hist: 256 unsigned ints. All four are HOST pointers (outputs).
// You own all device allocations and streams. Single-threaded caller. solve() is synchronous.
void solve(const float* h_data, long long n, double* h_sum, float* h_min, float* h_max, unsigned int* h_hist);
```
`solve` has C++ linkage.

## Requirements
### Functional
- `*h_sum` = Σ h_data[i] with error at most `1e-5 · Σ h_data[i]` (accumulate in double and you are far inside this).
- `*h_min`, `*h_max`: the exact minimum and maximum.
- `h_hist[b]` = the number of elements in bin `b`, exact (`Σ h_hist = n`).

### Non-functional
- Host memory mode: **pinned**.
- Judge-enforced budget (resources card):
  - **peak device memory ≤ 128 MB** (the 2 GiB array does not fit; stream it),
  - host→device bytes ≤ `4n + 1 MB` (every element is uploaded once), device→host bytes ≤ 1 MB,
  - at most 16 device allocations, no extra pinned memory (≤ 1 MB),
  - no device memory left allocated when `solve` returns.
- Only CUDA runtime + device code. The counters intercept the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured with `n = 536,870,912` (2 GiB).
- The CPU reference needs a few seconds for the 2 GiB test; the judge computes it once per run.

## Example
```
solve(h_data = [0, 0.5, 1, 0.25], n = 4)
sum = 1.75, min = 0, max = 1
hist: bin 0 = 1, bin 64 = 1, bin 128 = 1, bin 255 = 1, all other bins 0

solve(h_data = [0.75], n = 1)
sum = 0.75, min = 0.75, max = 0.75
hist: bin 192 = 1, all other bins 0
```

## Constraints
- 1 ≤ n ≤ 536,870,912
- 0 ≤ h_data[i] ≤ 1 (no NaN, no negative zero)
