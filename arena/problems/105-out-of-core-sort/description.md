A log-processing service has to sort a billion-byte pile of 32-bit keys, a quarter of a billion `uint32` values, that sits in pinned host memory. The GPU is fast enough, but its memory budget for this job is **256 MB**, a quarter of the data. Sorting must therefore be *out of core*: sort pieces that fit on the device, then combine the sorted pieces, and do it fast.

You have to bring your own GPU sort (thrust, CUB and friends are forbidden), and you have to decide **how to combine** the sorted pieces: on the CPU, on the GPU, or with some splitting scheme that avoids merging. The design trade-offs are the core of this problem.

## API
```cpp
// h_data: HOST pointer to PINNED memory (allocated with cudaMallocHost by the caller), n uint32 keys.
// Sort the keys IN PLACE in ascending order. Single-threaded caller. solve() is synchronous.
// You own all device allocations and streams, and any extra host memory you allocate (pinned scratch is counted).
void solve(uint32_t* h_data, long long n);
```
`solve` has C++ linkage.

## Requirements
### Functional
- After `solve`, `h_data[0] ≤ h_data[1] ≤ … ≤ h_data[n-1]`, and the multiset of keys is unchanged (duplicates included).
- Works for any `n ≥ 1`, any key distribution (random, many duplicates, all equal, already sorted or reversed).

### Non-functional
- Host memory mode: **pinned** for `h_data`.
- Judge-enforced budget (resources card):
  - **peak device memory ≤ 256 MB**,
  - host→device bytes ≤ `2.05 · 4n + 1 MB` and device→host bytes ≤ `2.05 · 4n + 1 MB` (you may cross PCIe about twice, not three times),
  - extra pinned host memory ≤ `4n + 1 MB`,
  - at most 64 device allocations,
  - no device memory left allocated when `solve` returns.
- Only CUDA runtime + device code and the C++ standard library on the host. Counters intercept the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured with `n = 268,435,456` (1 GiB of keys), random. The judge restores the input before every timed call.
- Correctness of the big test is verified by checking the ascending order and a 64-bit multiset hash of all keys (a CPU sort of a gigabyte would take far too long); the smaller tests up to 5M keys are compared against `std::sort` exactly.

## Example
```
solve(h_data = [5, 3, 9, 3, 1], n = 5)
h_data = [1, 3, 3, 5, 9]

solve(h_data = [7], n = 1)
h_data = [7]
```

## Constraints
- 1 ≤ n ≤ 268,435,456
- 0 ≤ h_data[i] ≤ 4,294,967,295
