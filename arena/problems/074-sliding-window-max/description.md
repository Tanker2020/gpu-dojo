Write a program that computes the **maximum of every window of `W` consecutive elements** of an array (the sliding-window maximum, a staple of signal processing, time-series features and morphological image filters).

`x` has `N` floats. The output has `N - W + 1` entries: `out[i] = max(x[i], x[i+1], …, x[i+W-1])` for `i = 0 … N-W`. Only complete windows are reported (no padding at the borders). The result is compared exactly.

The serial textbook solution keeps a monotonic deque and runs in `O(N)` time, but it is inherently sequential. A GPU solution needs another idea, and the cost of the obvious one grows with `W`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- `x` and `out` do not alias. You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- Values are finite floats and may all be negative.

## Constraints
- 1 ≤ W ≤ min(N, 4096); 1 ≤ N ≤ 100,000,000
- -1000.0 ≤ x[i] ≤ 1000.0
- Performance is measured with N = 33,554,432 and W = 16, 1000 and 4096
