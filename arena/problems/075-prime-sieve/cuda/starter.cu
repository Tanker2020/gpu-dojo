#include <cuda_runtime.h>
#include <cstdint>

// TODO: write your kernel(s). You may allocate scratch memory with cudaMalloc.

// is_prime: N + 1 bytes (OUTPUT): is_prime[n] = 1 if n is prime, 0 otherwise, for n = 0 ... N (0 and 1 are not prime).
// count: ONE int (OUTPUT, its initial contents are undefined): the number of primes <= N.
void solve(uint8_t* is_prime, int* count, int N) {
    // TODO: launch your kernel(s)
}
