A simulation code works on thousands of tiny, independent matrix products: per-cell Jacobians, small blocks of a block-sparse matrix, per-sample attention heads. Each product is small (every dimension is between 1 and 32) and the sizes differ from matrix to matrix. The data sits in host memory; you must compute every product `C_i = A_i · B_i` and hand the results back in host memory.

Matrix `i` has `A_i` of shape `M_i × K_i`, `B_i` of shape `K_i × N_i`, and `C_i` of shape `M_i × N_i`, all row-major. The `A` matrices are packed back to back in `h_A` (matrix `i` starts right after matrix `i-1`), and likewise `B` in `h_B` and `C` in `h_C`. The triples `(M_i, K_i, N_i)` are in `h_dims[3i], h_dims[3i+1], h_dims[3i+2]`.

## API
```cpp
// All pointers are HOST pointers to ordinary (pageable) memory. h_A, h_B, h_dims are read-only. h_C is uninitialized on entry.
// Total sizes: h_A has sum(M_i*K_i) floats, h_B has sum(K_i*N_i), h_C has sum(M_i*N_i), h_dims has 3*count ints.
// You own all device allocations. Single-threaded caller. solve() is synchronous.
void solve(const float* h_A, const float* h_B, float* h_C, const int* h_dims, int count);
```
`solve` has C++ linkage.

## Requirements
### Functional
- `h_C` holds `C_i = A_i · B_i` for every `i < count`. The test values are small integers stored as floats, so all sums are exact and any summation order gives bit-identical results; the check is exact equality.

### Non-functional
- Host memory mode: **pageable**.
- Judge-enforced budget (resources card):
  - **at most 12 `cudaMemcpy`-family calls** in total and at most 12 device allocations: thousands of tiny copies are not acceptable,
  - host→device bytes ≤ `1.5 ×` the input bytes + 1 MB (you may upload a small table of offsets), device→host bytes ≈ the size of `h_C` (≤ 1.01× + 64 KB),
  - peak device memory ≤ `2 ×` input + `2 ×` output + 1 MB,
  - no device memory left allocated when `solve` returns.
- Only CUDA runtime + device code. The counters intercept the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured with `count = 10,000`, dimensions random in 1..32 (about 22 MB uploaded, 11 MB downloaded). A reference that issues one launch for the whole batch sets the bar: launching 10,000 kernels is slow.

## Example
```
solve(count = 2)
dims = [2,2,2,  1,3,1]
A_0 = [[1,2],[3,4]],  B_0 = [[5,6],[7,8]]   ->  C_0 = [[19,22],[43,50]]
A_1 = [[1,2,3]],      B_1 = [[4],[5],[6]]   ->  C_1 = [[32]]
h_C = [19, 22, 43, 50, 32]

solve(count = 1)   dims = [1,1,1], A = [3], B = [4]
h_C = [12]
```

## Constraints
- 1 ≤ count ≤ 100,000
- 1 ≤ M_i, K_i, N_i ≤ 32
- -8 ≤ A, B values ≤ 8 in the tests (integers)
