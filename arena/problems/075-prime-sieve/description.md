Write a program that finds all primes up to `N`. Output the flag array `is_prime[0 … N]` (`1` if the index is prime, `0` otherwise; `0` and `1` are not prime) **and** the number of primes `≤ N` in `count`.

The sieve of Eratosthenes does it in about `N log log N` operations: for every prime `p ≤ √N`, mark `p², p²+p, p²+2p, …` as composite. It looks sequential (you need the small primes before you know what to cross off), but only the primes up to `√N` are needed to sieve everything, and those are a tiny set (1229 of them for `N = 10⁸`), so the rest can be sieved in independent segments.

`is_prime` has `N + 1` bytes and `count` is a single `int`. **Their initial contents are undefined** (`count` in particular is not zero; the harness fills both with a garbage pattern): write every `is_prime` byte and initialize `count` yourself. The result is compared exactly.

## Implementation requirements
- Implement `solve` with the given signature; you choose the kernels and the launch configuration. Note the signature: no input arrays, two outputs, then the scalar.
- `solve` has C++ linkage. External libraries (cuBLAS, CUB, Thrust, ...) are not allowed.
- You may allocate scratch memory with `cudaMalloc`; its cost counts toward your runtime. All device pointers are at least 16-byte aligned.
- Many threads storing the same value (a 0) to the same byte is a benign write conflict in practice, but if you use shared memory, prefer atomics (the racecheck sanitizer is run on this problem).

## Constraints
- 1 ≤ N ≤ 100,000,000
- Performance is measured with N = 100,000,000 and N = 30,000,000
