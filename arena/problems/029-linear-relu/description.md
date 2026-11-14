Write a program that computes a **fully connected layer followed by ReLU**, the building block of an MLP. For a batch of `batch` inputs `X` (`batch × in_f`, row-major), a weight matrix `W` (`out_f × in_f`, row-major, one row per output feature) and a bias vector `bias` (`out_f`):

`Y[b][o] = max(0, bias[o] + sum over k of X[b][k] * W[o][k])`

`Y` is `batch × out_f`, row-major. This is a matrix multiplication `X · Wᵀ` with a fused epilogue (bias and activation); fusing them saves a full pass over `Y`. The result is compared with a tolerance (absolute 1e-3 plus relative 1e-4). A direct one-thread-per-output kernel is accepted, but the performance tier rewards using the memory hierarchy.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `X`, `W` and `bias` must not be modified. Every element of `Y` must be written.
## Constraints
- 1 ≤ batch ≤ 4096
- 1 ≤ in_f, out_f ≤ 8192
- -1.0 ≤ X, W, bias ≤ 1.0
- Performance is measured with batch = 2048, in_f = 1024, out_f = 2048
