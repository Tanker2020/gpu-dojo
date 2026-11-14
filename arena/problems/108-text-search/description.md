A log-analysis service greps a huge text blob (hundreds of megabytes, held in pinned host memory) for a fixed pattern of up to 64 bytes and reports **how many times it occurs**. The text is much larger than the device-memory budget for the job, so it has to be processed in chunks, and the tricky part is the seam between chunks: a match that starts near the end of one chunk and ends in the next must be found, and found only once.

Count **all** occurrences, **overlapping ones included**: the pattern `aa` occurs 3 times in `aaaa`, at positions 0, 1 and 2. The comparison is exact on bytes.

## API
```cpp
// h_text: HOST pointer to PINNED memory, n bytes (read-only). h_pattern: HOST pointer, m bytes, 1 <= m <= 64 (read-only).
// h_count: HOST pointer to one long long (output): the number of start positions s in [0, n - m] with
//          h_text[s + j] == h_pattern[j] for all j < m.  (0 if n < m.)
// You own all device allocations and streams. Single-threaded caller. solve() is synchronous.
void solve(const char* h_text, long long n, const char* h_pattern, int m, long long* h_count);
```
`solve` has C++ linkage.

## Requirements
### Functional
- `*h_count` is the exact number of occurrences, overlaps included, for any `n ≥ 1` and `1 ≤ m ≤ 64` (also when `n < m`).
- The text may contain any byte values. The tests place matches around every power-of-two boundary from 1 MiB to 64 MiB (some cross the boundary, some start exactly at it or just after it), so any reasonable chunk size is tested at its seams.

### Non-functional
- Host memory mode: **pinned**.
- Judge-enforced budget (resources card):
  - **peak device memory ≤ 128 MB** (the benchmark text is 512 MiB),
  - host→device bytes ≤ `1.05 × n + 1 MB` (every byte goes up once, plus the halo overlap between chunks), device→host ≤ 1 MB,
  - at most 32 device allocations, no extra pinned memory (≤ 1 MB),
  - no device memory left allocated when `solve` returns.
- Only CUDA runtime + device code. The counters intercept the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured with `n = 536,870,912` (512 MiB) and a 32-byte pattern: the text is mostly `a` (90%), so the pattern's first bytes match almost everywhere and a search kernel that compares byte by byte does real work.

## Example
```
solve(h_text = "abracadabra abracadabra", n = 23, h_pattern = "abra", m = 4)
*h_count = 4          (positions 0, 7, 12, 19)

solve(h_text = "aaaa", n = 4, h_pattern = "aa", m = 2)
*h_count = 3          (positions 0, 1, 2: overlapping matches count)
```

## Constraints
- 1 ≤ n ≤ 1,073,741,824
- 1 ≤ m ≤ 64
