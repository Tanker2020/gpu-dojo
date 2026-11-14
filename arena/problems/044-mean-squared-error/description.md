Write a program that computes the **mean squared error** between a prediction vector and a target vector, both of `N` floats:

`out = (1 / N) * sum over i of (pred[i] - target[i])²`

The result is one float written to `out[0]`. The output is compared with the value computed in double precision with a relative tolerance of `1e-4` (and `1e-6` absolute, for the case where every difference is zero). Float accumulation done sensibly (a per-thread running sum plus a tree reduction) satisfies this by a wide margin; a single float running total updated element by element does not at tens of millions of elements, and neither does the algebraically equal but numerically fragile `mean(p²) − 2·mean(p·t) + mean(t²)` when the values are large and close together.

This is the loss function of regression, and the same two-input reduction pattern appears in L1 loss, cosine similarity and many metrics.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `out` is one float and is uninitialized when `solve` is called; `pred` and `target` must not be modified.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. A buffer allocated once (for example in a `static` variable) and reused across calls is fine, but note that scratch memory may contain garbage from a previous call.
- All device pointers are at least 16-byte aligned.
## Constraints
- 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ pred[i], target[i] ≤ 2000.0 in the tests
- Performance is measured with N = 40,000,000
