Write a program that applies the **Walsh-Hadamard transform** to every row of a matrix. The Hadamard matrix `H_n` (n a power of two) is built recursively: `H_1 = [1]` and `H_{2m} = [[H_m, H_m], [H_m, -H_m]]`. It is used in signal processing, in randomized-rotation tricks that make LLM weights and activations easier to quantize (QuIP, QuaRot), and as the simplest "fast transform" there is.

`x` is an `M × n` matrix in row-major layout (row `r` starts at `x[r * n]`). For each row, `y = H_n · x`, that is `y[i] = Σ_j (-1)^popcount(i & j) · x[j]`: the **natural (Sylvester) order, with no normalization** (there is no `1/√n` factor). It is computed in `n · log2(n)` additions by log2(n) butterfly stages: stage `h = 1, 2, 4, …, n/2` replaces `(a, b) = (t[i], t[i + h])` by `(a + b, a − b)` for every `i` whose bit `h` is clear.

Inputs are small integers, so every sum is exact in `float` and any evaluation order gives the same result (the checker tolerance is `0.001`).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` and `y` do not alias. All device pointers are at least 16-byte aligned.
- `n` is always a power of two (1, 2, 4, ..., 8192).

## Constraints
- 1 ≤ n ≤ 8192 (a power of two); 1 ≤ M; M · n ≤ 100,000,000
- -8 ≤ x[i] ≤ 8, integers
- Performance is measured with (M, n) = (65536, 1024), (8192, 8192) and (1000000, 64)
