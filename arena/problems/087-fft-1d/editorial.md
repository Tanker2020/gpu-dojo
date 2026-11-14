## Overview
The DFT `X[k] = sum_n x[n] e^{-2 pi i nk/N}` costs `N^2` multiply-adds. The **Cooley-Tukey** idea cuts it to `N log N`: with `w = e^{-2 pi i / N}`, the transform of `N` points is two transforms of `N/2` points (even and odd samples), `E` and `O`, combined by `N/2` *butterflies*: `X[k] = E[k] + w^k O[k]` and `X[k + N/2] = E[k] - w^k O[k]`. Applied recursively that is `log2 N` stages of `N/2` butterflies. The `w^k` are the **twiddle factors**.

There is almost no arithmetic per byte (about `5 N log2 N` flops over `16 N` bytes of mandatory traffic), so on a GPU an FFT is a question of **how many times the data crosses DRAM**. A radix-2 FFT crosses it `log2 N` times (24 for `N = 2^24`). Related ideas: butterflies are the same shape as the Walsh-Hadamard transform ([Problem 68](#/arena/hadamard-transform)), and staging data in shared memory is [Puzzle 8](#/puzzles/p08_shared_reverse); the scan structure of [Puzzle 12](#/puzzles/p12_prefix_sum) (log-depth passes over the data) is the closest relative.

## Approach 1: radix-2, one kernel per stage
### Intuition
The textbook iterative algorithm: permute the input into bit-reversed order (index bits reversed), then for `h = 1, 2, 4, ..., N/2` run one kernel in which thread `b` does butterfly number `b`: it combines elements `i0` and `i0 + h` with the twiddle `e^{-2 pi i j / 2h}`. The twiddle is computed with `sincospif`, whose argument `-j/h` is exact in a float because `h` is a power of two.

### Implementation
```include cuda/naive.cu
```

### Complexity
`O(N log N)` work, but `log2 N + 1` kernels, each reading and writing all of the data: `16 N (log2 N + 1)` bytes, 6.7 GB for `N = 2^24`. Measured 14.8 ms for `2^24` and 7.0 ms for `2^23` (about 450 GB/s of actual traffic: it is bandwidth-bound, just with 24 times too many passes), 10x slower than the best version here.

## Approach 2: large-radix Stockham passes with the butterflies in shared memory
### Intuition
Do 8 stages (a radix-256 step) in shared memory per pass over DRAM. `2^24` points then need 3 passes instead of 24. The Stockham formulation is convenient because it needs neither a bit-reversal pass nor an in-place index puzzle: with `Ns` the product of the radices already done, one pass computes, for every column `j` in `0 .. N/R - 1`,

1. load `R` elements `in[j + r N/R]`, `r = 0 .. R-1`, and multiply element `r` by `e^{-2 pi i r (j mod Ns) / (Ns R)}` (the twiddle that links this pass to the previous ones);
2. do an `R`-point FFT on them;
3. store result `k` to `out[(j / Ns) Ns R + (j mod Ns) + k Ns]`.

A block handles `C = 4096 / R` consecutive columns at once: the loads for consecutive columns are consecutive addresses, so they coalesce; the `R`-point FFTs run side by side in shared memory (inputs are placed in bit-reversed order so the in-place radix-2 stages produce natural order; rows of the shared tile are indexed by `r`, columns by `c`, so threads working on neighbouring columns hit different banks); and the store mapping is arranged so consecutive threads write consecutive output addresses (runs of `min(Ns, C)` elements, 128 bytes for the later passes). The bits are divided evenly among the passes (24 bits: 8+8+8, 17 bits: 6+6+5), and the last pass writes `output` directly, with a ping-pong scratch buffer in between.

### Implementation
```include cuda/solution.cu
```

### Complexity
Same `O(N log N)` arithmetic; 3 passes for `N = 2^24` (`ceil(log2 N / 8)` in general), i.e. `48 N` bytes. Measured 1.41 ms for `2^24` (about 570 GB/s of actual traffic, 85% of peak) and 0.69 ms for `2^23`. Twiddles are `sincospif` calls in the load phase (50 million for `2^24`); they cost nothing visible because the kernel waits for DRAM anyway.

Accuracy: the relative L2 error against a double-precision FFT is `1.2e-7` (`N = 1024`) to `1.9e-7` (`N = 2^24`) for this kernel and `1.2e-7` to `1.8e-7` for the radix-2 one, both at float rounding level; the checker allows `2e-6`.

## Performance on your GPU
```perf-table
```
The GB/s column counts the minimum traffic (read and write once, `16 N` bytes), so values above 200 GB/s are not possible for 3 passes; the real traffic of the fast version is three times that.

## Common mistakes
- **The wrong sign in the exponent** (computing the inverse transform), in the pass twiddles or in the butterfly twiddles: Wrong Answer on Example 1; Example 2 (a shifted impulse) is there to catch a conjugated spectrum.
- **Forgetting the bit-reversal** (or the equivalent index mapping): Wrong Answer on Example 1.
- **Forgetting the twiddle between passes** in a multi-pass FFT: correct up to `N = 256` (a single pass) and wrong from `N = 512` (8 of 20 tests pass before it); a wrong output stride is caught at the same test.
- **Not handling `N = 1`** (no passes, so the output is never written): Wrong Answer at N = 1.
- **A missing `__syncthreads()` between the butterfly stages**: Wrong Answer from the first size that uses the shared tile (N = 256), in this run (a race, so formally undefined behaviour).
- Computing twiddles with `__sinf`/`__cosf`, or with float `sinf`/`cosf` on an angle `-2*pi*j/(2h)`, was **Accepted** at this tolerance (relative L2 error 2e-6): measured, not a bug here. A recurrence for the twiddles would be, but I did not test it.

## Going further
- Fewer passes: with 12 bits per pass (4096-point FFTs, 64 KB of shared memory) `2^24` needs 2 passes, the classic *four-step* FFT. Registers instead of shared memory for radix-16 or radix-32 butterflies cut the shared-memory work.
- Real-input FFTs (half the work), batched and multi-dimensional FFTs (a 2D FFT is 1D FFTs on rows, a transpose, and 1D FFTs on columns; [Problem 12](#/arena/matrix-transpose)), convolution via FFT ([Problem 28](#/arena/conv1d-valid) for the direct method).
- cuFFT, VkFFT and FFTW generate such kernels per size and architecture; non-power-of-two sizes need mixed radices (3, 5, 7) or Bluestein's algorithm.
