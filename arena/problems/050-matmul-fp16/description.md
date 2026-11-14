Write a program that multiplies two half-precision matrices and returns a half-precision result, **accumulating in single precision**:

`C[i][j] = half( sum over k of float(A[i][k]) · float(B[k][j]) )`

`A` is `M × K`, `B` is `K × N` and `C` is `M × N`, all row-major `__half` arrays (element `(i, j)` of `A` is `A[i * K + j]`). The products and the running sum are computed in `float`, and the final sum is rounded once to half.

This is the arithmetic of mixed-precision training and of fp16 inference: the NVIDIA tensor cores (programmable through `nvcuda::wmma` in `<mma.h>`, or inline PTX) multiply 16 × 16 tiles of half values and accumulate in float at many times the speed of the ordinary FP32 pipes. The result is compared with a double-precision reference rounded to half, with an absolute tolerance of `1e-3` plus a relative tolerance of `2e-3` (a couple of half-precision ulps). Accumulating in half precision does not pass: one test sums 8,192 positive products.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `C` is uninitialized when `solve` is called; every element must be written. `A` and `B` must not be modified.
- `<cuda_fp16.h>` and `<mma.h>` are available (and already included by the judge). Use `__half`, `__half2float`, `__float2half`.
- M, N and K are arbitrary positive integers, not necessarily multiples of 16 or of 8.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned (but rows are only aligned if the width is a multiple of 8 elements).
## Constraints
- 1 ≤ M, N, K ≤ 8,192 (M · N ≤ 40,000,000)
- -1.0 ≤ A, B ≤ 1.0 in most tests (0 ≤ A, B < 1 in the long-K test); results stay far below the half range limit of 65,504
- Performance is measured with M = N = K = 2048 and with M = 4096, N = 2048, K = 1000
