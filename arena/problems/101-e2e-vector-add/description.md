You are writing the very first piece of a small numerical service: given two vectors `h_A` and `h_B` of `N` floats that live in **host (CPU) memory**, produce `h_C[i] = h_A[i] + h_B[i]` in host memory. The GPU is only a means to an end here, so the whole journey is yours: allocate device buffers, copy the inputs over, run a kernel, copy the result back, and release everything.

This is the first *Program* problem. In Kernel problems the judge hands you device pointers; here it hands you **host pointers** and times the whole call, transfers included.

## API
```cpp
// All three pointers are HOST pointers to ordinary (pageable) memory, N floats each.
// h_A and h_B are read-only inputs. h_C is the output: it is uninitialized when solve() is called.
// You own every device allocation you make. The caller is single-threaded.
void solve(const float* h_A, const float* h_B, float* h_C, int N);
```
`solve` has C++ linkage. When it returns, `h_C` must be fully written (the call is synchronous from the caller's point of view) and every device allocation you made must be freed.

## Requirements
### Functional
- `h_C[i] = h_A[i] + h_B[i]` for all `0 ≤ i < N`, in single precision (the result is exact for the tests' tolerance of 1e-6 relative).
- `solve` may be called many times (the benchmark calls it repeatedly), so it must leave no state behind.

### Non-functional
- Host memory is **pageable** (plain `malloc`ed memory).
- Resource budget, enforced by the judge (see the resources card after a Run or Submit):
  - at most **3** device allocations (`cudaMalloc` calls),
  - peak device memory at most `12 * N` bytes plus 1 MB,
  - host-to-device traffic at most `8 * N` bytes, device-to-host traffic at most `4 * N` bytes (that is: copy each input once, the output once),
  - **no leaked device memory**: after `solve` returns, live device bytes must be 0.
- Only CUDA runtime + device code. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed. The resource counters work by intercepting the CUDA runtime memory API (`cudaMalloc`, `cudaMemcpy`, ...), which is an honor system: it is there to teach you, not to be beaten.
- Performance (informational on this Easy problem) is measured with `N = 25,000,000`, end to end.

## Example
```
solve(h_A = [1, 2, 3, 4], h_B = [5, 6, 7, 8], h_C, N = 4)
h_C = [6, 8, 10, 12]

solve(h_A = [1.5, -1, 0], h_B = [0.5, 1, 0], h_C, N = 3)
h_C = [2, 0, 0]
```

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ h_A[i], h_B[i] ≤ 1000.0
