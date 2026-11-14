Write a program that computes the **Kullback-Leibler divergence** `KL(P ‖ Q)` for every row of two matrices of probability distributions. `P` and `Q` are `N × C` row-major matrices; every row of each is a probability distribution over `C` outcomes (non-negative entries that sum to 1). For each row `i`:

`out[i] = sum over j of P[i][j] · ln( P[i][j] / Q[i][j] )`

using the natural logarithm. Terms with `P[i][j] = 0` contribute exactly 0 (the usual convention `0 · log 0 = 0`). The inputs guarantee `Q[i][j] > 0` wherever `P[i][j] > 0`, so every term is finite; `Q` itself may contain zeros where `P` is zero as well. The result is non-negative (up to rounding) and 0 exactly when the rows are equal.

The result is compared with a double-precision reference with an absolute tolerance of `1e-4` plus a relative tolerance of `1e-3`.

KL divergence is the regulariser of variational autoencoders, the distillation loss between a teacher and a student model, and the penalty that keeps a fine-tuned policy close to its base model in RLHF.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` holds `N` floats and is uninitialized when `solve` is called; `P` and `Q` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine, but note that scratch memory may contain garbage from a previous call.
- All device pointers are at least 16-byte aligned. Because `C` can be odd, row `i` starts at a 16-byte aligned address only if `C % 4 == 0`.
## Constraints
- 1 ≤ N ≤ 2,000,000 and 1 ≤ C ≤ 200,000, with N · C ≤ 40,000,000
- P and Q rows are probability distributions; Q[i][j] > 0 whenever P[i][j] > 0
- Performance is measured with N = 2,048, C = 16,384 and with N = 524,288, C = 64
