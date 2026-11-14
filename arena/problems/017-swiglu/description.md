Write a program that computes the **SwiGLU** gated activation used in the feed-forward layers of LLaMA, PaLM and most modern LLMs. The input holds `2N` floats: a gate half `a` and a value half `b`. For every `0 ≤ i < N`:

`out[i] = silu(a[i]) * b[i]`  with  `silu(x) = x * sigmoid(x) = x / (1 + e^(-x))`

In a transformer, `a` and `b` are the two outputs of one fused up-projection, which is why they arrive as the two halves of a single buffer. The kernel is a pure elementwise gate; the interesting part is indexing two halves of one array and staying numerically sane for large `|a|`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `input` holds `2N` floats and must not be modified: the first `N` are the *gate* values `a` (`input[0..N)`), the next `N` are the *value* inputs `b` (`input[N..2N)`). They are two halves of one array, not interleaved.
- Every element of `out` (`N` floats) must be written. Results are compared with a tolerance (absolute 1e-4 plus relative 1e-4).
## Constraints
- 1 ≤ N ≤ 50,000,000
- -100.0 ≤ input[i] ≤ 100.0
- Performance is measured with N = 16,000,000
