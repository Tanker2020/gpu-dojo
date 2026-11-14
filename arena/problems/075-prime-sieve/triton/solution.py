"""Sieve of Eratosthenes.

is_prime is uint8 (N+1) and count is int32 (1); both start uninitialized (the
harness fills them with garbage), so every byte and the counter must be
written. N is a Python int with 1 <= N <= 100,000,000. is_prime[i] is 1 exactly
when i is prime; count is the number of primes <= N. The result is exact.

The solution first writes is_prime[i] = (i >= 2) and zeroes count, then for
every base p <= sqrt(N) launches a vectorized block that stores 0 at
p*p, p*p+p, ... (multiples of a composite base are already composite, so
launching them too is harmless and avoids reading device values back), and
finally sums the bytes with one atomic add per block.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the sieve on the host.
"""
import math
import triton
import triton.language as tl


@triton.jit
def init_kernel(is_prime_ptr, count_ptr, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i <= N
    tl.store(is_prime_ptr + i.to(tl.int64), (i >= 2).to(tl.uint8), mask=mask)
    if tl.program_id(0) == 0:
        tl.store(count_ptr, 0)


@triton.jit
def mark_kernel(is_prime_ptr, N, p, BLOCK: tl.constexpr):
    # One program owns BLOCK of the multiples p*p, p*p+p, ...
    m = p * p + (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64) * p
    mask = m <= N
    tl.store(is_prime_ptr + m, 0, mask=mask)


@triton.jit
def count_kernel(is_prime_ptr, count_ptr, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i <= N
    v = tl.load(is_prime_ptr + i.to(tl.int64), mask=mask, other=0)
    tl.atomic_add(count_ptr, tl.sum(v.to(tl.int32), axis=0))


def solve(is_prime, count, N):
    BLOCK = 1024
    nb = triton.cdiv(N + 1, BLOCK)
    init_kernel[(nb,)](is_prime, count, N, BLOCK=BLOCK)
    root = math.isqrt(N)
    for p in range(2, root + 1):
        first = p * p
        multiples = (N - first) // p + 1
        mark_kernel[(triton.cdiv(multiples, BLOCK),)](is_prime, N, p, BLOCK=BLOCK)
    count_kernel[(nb,)](is_prime, count, N, BLOCK=BLOCK)
