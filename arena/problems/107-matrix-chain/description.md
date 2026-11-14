A graphics/ML pipeline stores a long sequence of linear transforms as matrices of different shapes and needs their composition `A_1 · A_2 · … · A_k` once, as a single matrix. The matrices live in host memory, together they are larger than the device memory budget you are given, and, because matrix multiplication is associative but the shapes differ, the **order of the multiplications changes the cost enormously**: multiplying `p × q` by `q × r` takes `p·q·r` multiply-adds, and the cheapest parenthesization can be 50 times cheaper than multiplying left to right.

You must (1) choose a good order on the host, (2) run the multiplications on the GPU with your own GEMM kernel, and (3) keep the device memory under the budget by uploading matrices only when needed and freeing operands as soon as they are consumed.

## API
```cpp
// Matrix i (0-based) has h_dims[i] rows and h_dims[i+1] columns, so h_dims has k+1 entries.
// h_mats: HOST pointer, the k matrices packed back to back, each row-major. h_out: HOST pointer, h_dims[0] x h_dims[k]
// floats, the product A_0 * A_1 * ... * A_{k-1}, row-major. All host memory is pageable. h_mats and h_dims are read-only.
// You own all device allocations. Single-threaded caller. solve() is synchronous.
void solve(const float* h_mats, const int* h_dims, int k, float* h_out);
```
`solve` has C++ linkage.

## Requirements
### Functional
- `h_out` is the matrix product, to a tolerance of `1e-3 · max|C|` per element (different multiplication orders round differently; the tests scale the matrices so the product stays O(1)). For `k = 1` the output is the matrix itself.
- Any `k ≥ 1`, any positive dimensions (not necessarily multiples of your tile size).

### Non-functional
- Host memory mode: **pageable**.
- Judge-enforced budget (resources card):
  - **peak device memory ≤ 64 MB** (the big test has 94 MB of input matrices),
  - host→device bytes ≤ `1.01 ×` the input bytes + 1 MB (each matrix is uploaded at most once), device→host bytes ≈ the size of the result,
  - at most `4k + 8` device allocations,
  - no device memory left allocated when `solve` returns.
- Only CUDA runtime + device code; write the GEMM yourself (no cuBLAS). Counters intercept the CUDA runtime memory API (an honor system for learning, not a contest).
- Performance is measured on a chain of `k = 20` matrices with dimensions between 32 and 2048 (94 MB). The best order needs 0.75 giga multiply-adds; multiplying left to right needs 48 giga multiply-adds.

## Example
```
k = 2, dims = [2, 3, 2]
A_0 = [[1,2,3],[4,5,6]], A_1 = [[1,0],[0,1],[1,1]]
h_out = [[4, 5], [10, 11]]

k = 3, dims = [1, 2, 1, 2]
A_0 = [[1,2]], A_1 = [[3],[4]], A_2 = [[5,6]]
h_out = [[55, 66]]            ( (A_0 A_1) A_2 costs 2 + 2 multiply-adds, A_0 (A_1 A_2) costs 4 + 4 )
```

## Constraints
- 1 ≤ k ≤ 64
- 1 ≤ h_dims[i] ≤ 4,096
- total size of the matrices ≤ 512 MB; the product has at most 4,096 × 4,096 elements
