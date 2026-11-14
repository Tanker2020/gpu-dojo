Write a program that computes the **mean cross-entropy loss** of a classifier. `logits` is an `N × C` row-major matrix (row `i` holds the `C` raw class scores of sample `i`) and `labels[i]` is the correct class of sample `i`. The loss of one sample is the negative log-probability that the softmax of its logits assigns to the correct class:

`loss_i = -log( exp(x[i][y_i]) / sum over j of exp(x[i][j]) ) = log( sum over j of exp(x[i][j]) ) - x[i][y_i]`

The output is the mean `out[0] = (1/N) · sum over i of loss_i`.

Logits can be large (hundreds), so `exp` of a raw logit can overflow `float`. Compute the log-sum-exp in the numerically stable way, relative to the row maximum. The result is compared with a double-precision reference with an absolute tolerance of `1e-3` plus a relative tolerance of `1e-4`.

This is the loss that trains every classifier and every language model (where `C` is the vocabulary, tens of thousands, and `N` is the number of tokens in the batch).

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` is one float and is uninitialized when `solve` is called; `logits` and `labels` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine, but note that scratch memory may contain garbage from a previous call.
- All device pointers are at least 16-byte aligned. Because `C` can be odd, row `i` starts at a 16-byte aligned address only if `C % 4 == 0`.
## Constraints
- 1 ≤ N ≤ 4,000,000 and 1 ≤ C ≤ 200,000, with N · C ≤ 70,000,000
- 0 ≤ labels[i] < C
- Logits are finite, with |x| ≤ 500 in the tests
- Performance is measured with N = 2,048, C = 32,768 and with N = 1,048,576, C = 64
