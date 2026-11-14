Write a program that evaluates a **first-order linear recurrence** over `N` steps:

`h[0] = b[0]`, and for `t ≥ 1`: `h[t] = a[t] · h[t-1] + b[t]`

(equivalently `h[-1] = 0`). This is the core of linear RNNs and state-space models (Mamba, S4, RWKV, gated linear attention), an exponential moving average with a varying decay (`a[t] = 1 - α`, `b[t] = α·x[t]`), and the way IIR filters run on a GPU. The loop looks inherently sequential; the point of the problem is that it is not.

The checker compares with a sequential double-precision evaluation using `atol = 0.002` and `rtol = 0.001`. Float arithmetic in a different order gives slightly different roundings, which is fine; algorithms that are unstable in float (see the hints) are not.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `a`, `b` and `h` do not alias. You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- `a[0]` is irrelevant (`h[-1] = 0`). If you use inter-block communication (look-back), make sure no block can wait for a block that has not started.

## Constraints
- 1 ≤ N ≤ 100,000,000
- -1.0 ≤ a[t] ≤ 1.0 and -1.0 ≤ b[t] ≤ 1.0; the inputs are chosen so that |h[t]| stays below 1,000
- Performance is measured with N = 32,000,000 and N = 48,000,001
