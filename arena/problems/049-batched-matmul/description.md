Write a program that multiplies a **batch** of independent matrix pairs. `A` holds `batch` matrices of shape `M × K`, `B` holds `batch` matrices of shape `K × N`, and `C` receives `batch` matrices of shape `M × N`:

`C[b] = A[b] · B[b]`  for every `b` in `[0, batch)`

All three arrays are stored back to back, each matrix row-major: element `(i, j)` of matrix `b` of `C` is `C[b * M * N + i * N + j]`, and likewise for `A` (`b * M * K + i * K + j`) and `B` (`b * K * N + i * N + j`).

Batched GEMM is the shape of multi-head attention (`Q·Kᵀ` and `P·V` for every head and sequence), of grouped and depthwise operations, and of any workload with many small independent products. The batch is not a loop around problem 48: with small matrices one multiplication does not fill the GPU, and the launch cost of a thousand tiny kernels dominates. The sizes in the benchmark span both regimes. Use ordinary FP32 arithmetic. Results are compared with a double-precision reference with an absolute tolerance of `1e-3` plus a relative tolerance of `1e-4`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `C` is uninitialized when `solve` is called; every element must be written. `A` and `B` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine, but note that scratch memory may contain garbage from a previous call.
- All device pointers are at least 16-byte aligned (but individual matrices are only aligned if their size is a multiple of 4 elements).
## Constraints
- 1 ≤ batch ≤ 100,000; 1 ≤ M, N, K ≤ 4,096 with batch · M · K, batch · K · N and batch · M · N ≤ 50,000,000
- -1.0 ≤ A, B ≤ 1.0 in the tests
- Performance is measured with batch = 8, M = N = K = 1024 and with batch = 4096, M = N = K = 64
