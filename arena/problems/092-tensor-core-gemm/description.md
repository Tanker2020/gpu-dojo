Write a program that multiplies two **half-precision** matrices on the **tensor cores** and returns a **single-precision** result:

`C = A · B`, where `A` is `M × K` and `B` is `K × N` (both `__half`) and `C` is `M × N` (`float`), all row-major (element `(i, j)` of `A` is `A[i * K + j]`, of `B` is `B[i * N + j]`, of `C` is `C[i * N + j]`):

`C[i][j] = Σ over k of A[i][k] * B[k][j]`

Every product of two halves is exact in float (11-bit significands multiply into 22 bits), so the only rounding in the result is the rounding of the **sums**. They must be accumulated in **float** (or better): the tensor cores do exactly this (`D = A·B + C` on small tiles, half inputs, float accumulators). A kernel that accumulates in half rounds after every addition; with positive data the sum quickly reaches magnitudes where a half can no longer represent the next increment, and the result is wrong by percents. The judge compares with a double-precision reference with an absolute tolerance of `1e-3` plus a relative tolerance of `1e-4`, which allows float rounding in any summation order and rejects half accumulation.

This problem is about **reaching the speed of the tensor cores**. The CPU-sized tests check correctness for every ugly shape (dimensions that are not multiples of 8 or 16, vectors, a single element); the performance tests are large squares where a hand-tuned kernel is compared with the reference on this GPU. You may use the WMMA API (`<mma.h>`), inline PTX (`mma.sync`, `ldmatrix`, `cp.async`), or anything else that compiles, but not a library.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUTLASS, CUB, Thrust, ...) are not allowed. The headers `<cuda_fp16.h>` and `<mma.h>` may be used.
- `A` and `B` must not be modified. `C` is uninitialized when `solve` is called; you must write all `M * N` entries (no `beta`, no accumulation into old values).
- M, N, K can be any positive integers. A row of `A` is only 16-byte aligned (for vector loads and `cp.async`) when `K` is a multiple of 8; a row of `B` when `N` is a multiple of 8; a row of `C` only when `N` is a multiple of 4 (for float4 stores). All device pointers are at least 16-byte aligned.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. Dynamic shared memory above 48 KB must be enabled with `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`.

## Constraints
- 1 ≤ M, N, K ≤ 8,192
- -1.0 ≤ A[i][k], B[k][j] ≤ 1.0 in the tests (rounded to half), except in the long-sum tests, where all values are in [0, 1]
- Performance is measured with M = N = K = 4096 and with M = 4096, N = 2048, K = 1000
