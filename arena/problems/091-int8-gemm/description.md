Write a program that multiplies two **8-bit integer matrices** and returns the exact **32-bit integer** result:

`C = A · B`, where `A` is `M × K` and `B` is `K × N` (both `int8_t`, values from -128 to 127) and `C` is `M × N` (`int`), all row-major (element `(i, j)` of `A` is `A[i * K + j]`, of `B` is `B[i * N + j]`, of `C` is `C[i * N + j]`):

`C[i][j] = Σ over k of A[i][k] * B[k][j]`

This is the core operation of quantized neural-network inference: weights and activations are stored as int8 (a quarter of the memory traffic of float), every product is computed exactly, and the sums are accumulated in 32 bits. There is **no rounding and no tolerance**: your `C` must equal the true integer result, bit for bit.

The arithmetic has traps. A product of two int8 values reaches `(-128) * (-128) = 16,384`, so a sum of only two such terms already overflows a 16-bit accumulator, and a sum of K = 8,192 of them is 134,217,728 = 2²⁷ (an `int` holds up to 2,147,483,647 = 2³¹ - 1, so that is fine). A 32-bit **float** accumulator is not exact once partial sums pass 2²⁴ = 16,777,216, which these tests reach. `int8_t` is signed: reading the bytes as `unsigned char` turns -1 into 255. The GPU has dedicated instructions for this operation, the `__dp4a` intrinsic (four int8 multiplies added to an int, on ordinary cores) and the int8 tensor-core fragments of the WMMA API; you are free to use either, or neither.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `A` and `B` must not be modified. `C` is uninitialized when `solve` is called; you must write all `M * N` entries.
- M, N, K can be any positive integers: not necessarily multiples of 4, 16 or of your tile sizes. Rows of `A` and `B` are only aligned for vector loads when `K` (respectively `N`) is a multiple of the vector width.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.

## Constraints
- 1 ≤ M, N ≤ 8,192; 1 ≤ K ≤ 8,192 (so every `C[i][j]` fits in an `int`: |C| ≤ 8,192 · 16,384 = 2²⁷)
- -128 ≤ A[i][k], B[k][j] ≤ 127
- Performance is measured with M = N = K = 4096 and with M = 4096, N = 2048, K = 1001
