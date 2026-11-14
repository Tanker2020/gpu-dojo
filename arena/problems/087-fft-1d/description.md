Write a program that computes the **discrete Fourier transform** of a complex signal with the **fast Fourier transform** (FFT).

`input` holds `N` complex numbers `x[0..N-1]`, stored *interleaved*: the real part of `x[n]` is `input[2n]` and its imaginary part is `input[2n+1]` (so the array has `2N` floats). Write the forward transform

`X[k] = Σ_{n=0}^{N-1} x[n] · exp(-2πi · n·k / N)`,   `k = 0 … N-1`

to `output`, in the same interleaved layout. There is **no 1/N scaling**, and the exponent has a **minus** sign (the opposite sign is the inverse transform, and gives the complex conjugate spectrum for a real input). `N` is a power of two, `N = 2^m` with `0 ≤ m ≤ 24`; for `N = 1` the output is the input.

Evaluating the sum directly takes `O(N²)` operations; the FFT needs `O(N log N)` by splitting the transform recursively into even and odd samples. On a GPU the interesting question is memory traffic: the textbook radix-2 algorithm makes `log2(N)` passes over the whole array. Fast implementations do several of those stages inside shared memory, so a 16-million-point transform needs only a handful of passes. The input is generated in several ways (random, a pure tone, an impulse, a constant), because each exposes a different class of bug: a wrong direction, a missing bit reversal, or a bad twiddle factor.

**How the output is checked.** The rounding error of a single-precision FFT grows with the size and the energy of the whole signal, not with the size of any one output value, so a per-element tolerance would be either too strict for the large bins or useless for the small ones. The checker therefore compares against a double-precision FFT with a single *relative L2 error*: it passes if `sqrt(Σ|got[k]−exp[k]|²) ≤ 2·10⁻⁶ · sqrt(Σ|exp[k]|²)`. A correct float implementation is around `2·10⁻⁷`, even at `N = 2^24`.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration.
- `solve` has C++ linkage. External libraries (cuFFT, CUB, Thrust, ...) are not allowed.
- `input` must not be modified. `output` is uninitialized when `solve` is called and holds `2N` floats when it returns. `input` and `output` do not alias.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- Compute every twiddle factor directly (for example with `sincospif` or `sincosf`, or from a table), not by repeated multiplication, whose rounding error grows with the number of steps. Ordinary float accuracy of the twiddles is enough for the checker.

## Constraints
- `N = 2^m`, 1 ≤ N ≤ 16,777,216 (2^24)
- Inputs are finite floats of any scale (tests use standard deviations from `1e-4` to `1e4`); the tolerance is relative to the signal energy
- Performance is measured with N = 16,777,216 and N = 8,388,608
