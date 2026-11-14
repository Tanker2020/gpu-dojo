# This naive version is slower because one program owns one base value and
# walks all of its multiples by itself in BLOCK-wide vector steps. It launches
# only about 1229 tiny grids (one block of work each, serial over the whole
# multiple range), while the solution gives every range tile a separate grid
# entry, so the GPU sees thousands of independent 1024-store blocks.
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
def walk_kernel(is_prime_ptr, N, p, BLOCK: tl.constexpr):
    # One program walks every multiple of p in BLOCK-wide vector steps.
    first = p * p
    count = (N - first) // p + 1
    lane = tl.arange(0, BLOCK)
    for base in range(0, count, BLOCK):
        step = base + lane
        tl.store(is_prime_ptr + first + step.to(tl.int64) * p, 0, mask=step < count)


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
        walk_kernel[(1,)](is_prime, N, p, BLOCK=BLOCK)
    count_kernel[(nb,)](is_prime, count, N, BLOCK=BLOCK)
