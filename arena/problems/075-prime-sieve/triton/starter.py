"""Sieve of Eratosthenes.

is_prime is uint8 (N+1) and count is int32 (1); both start uninitialized (the
harness fills them with garbage), so every byte and the counter must be
written. N is a Python int with 1 <= N <= 100,000,000. is_prime[i] is 1 exactly
when i is prime; count is the number of primes <= N. The result is exact.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the sieve on the host.
"""
import triton
import triton.language as tl


@triton.jit
def init_kernel(is_prime_ptr, count_ptr, N, BLOCK: tl.constexpr):
    # TODO: write is_prime[i] = (i >= 2) for every i in [0, N] and set count
    # to 0 (program 0 can do the single counter store).
    pass


@triton.jit
def mark_kernel(is_prime_ptr, N, p, BLOCK: tl.constexpr):
    # TODO: this program owns BLOCK multiples of p starting at p*p; store 0
    # at p*p + (pid*BLOCK + lane)*p while the index is <= N.
    pass


@triton.jit
def count_kernel(is_prime_ptr, count_ptr, N, BLOCK: tl.constexpr):
    # TODO: sum this block's bytes in int32 and atomic-add the total into count.
    pass


def solve(is_prime, count, N):
    import math
    BLOCK = 1024
    nb = triton.cdiv(N + 1, BLOCK)
    init_kernel[(nb,)](is_prime, count, N, BLOCK=BLOCK)
    root = math.isqrt(N)
    for p in range(2, root + 1):
        first = p * p
        multiples = (N - first) // p + 1
        mark_kernel[(triton.cdiv(multiples, BLOCK),)](is_prime, N, p, BLOCK=BLOCK)
    count_kernel[(nb,)](is_prime, count, N, BLOCK=BLOCK)
