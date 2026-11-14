You are building the GPU stage of a data-preparation service. Each job is a huge array of 32-bit unsigned integers (a gigabyte or more) that sits in **pinned host memory**. For every element you apply `rounds` rounds of a fixed mixing function and write the results to a second pinned buffer. The transform is cheap per element but expensive in total, and the data has to cross PCIe twice, so the job only runs fast if **upload, compute and download overlap**.

One round maps `x` to:
```
x ^= x >> 16;   x *= 0x45d9f3b;   x ^= x >> 13;   x += 0x9e3779b9;     (all arithmetic modulo 2^32)
```
and `out[i]` is `in[i]` after `rounds` rounds. The output is bit-exact.

## API
```cpp
// h_in, h_out: HOST pointers to PINNED memory (allocated with cudaMallocHost by the caller), n uint32 each.
// h_in is read-only. h_out is uninitialized on entry. The two buffers do not overlap.
// You own every device allocation and every stream/event you create. Single-threaded caller.
// solve() is synchronous: h_out is complete when it returns, and all your streams are destroyed.
void solve(const uint32_t* h_in, uint32_t* h_out, long long n, int rounds);
```
`solve` has C++ linkage.

## Requirements
### Functional
- `h_out[i] = mix(h_in[i], rounds)` for all `0 ≤ i < n`, for any `n ≥ 1` (including sizes that are not multiples of your chunk size).
- `solve` may be called many times: leave no state behind.

### Non-functional
- Host memory mode: **pinned** (so `cudaMemcpyAsync` can run concurrently with kernels and with copies in the other direction).
- Judge-enforced budget (resources card):
  - host→device bytes ≤ `4n`, device→host bytes ≤ `4n` (each byte crosses once),
  - peak device memory ≤ `max(8n bytes, 256 MB) + 1 MB`,
  - at most 16 device allocations; do not allocate extra pinned memory (≤ 1 MB),
  - no device memory left allocated when `solve` returns.
- Only CUDA runtime + device code; no external libraries. The counters intercept the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is graded end to end on `n = 268,435,456` (1 GiB in, 1 GiB out), `rounds = 96`, against a reference that pipelines the work across streams.
- The correctness check of the 1 GiB test is done on the GPU by the judge (the CPU would need minutes); the smaller tests are checked against a CPU reference.

## Example
```
solve(h_in = [0, 1, 2, 3], h_out, n = 4, rounds = 1)
h_out = [2654435769, 2727688080, 2800940392, 2874158896]

solve(h_in = [4294967295], h_out, n = 1, rounds = 2)
h_out = [755289334]
```

## Constraints
- 1 ≤ n ≤ 536,870,912
- 1 ≤ rounds ≤ 1,000
