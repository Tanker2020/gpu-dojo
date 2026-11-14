import triton
import triton.language as tl


@triton.jit
def hash_kernel(in_ptr, out_ptr, rounds, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(in_ptr + i.to(tl.int64), mask=mask, other=0).to(tl.uint32)
    for _ in range(rounds):
        h = tl.full((BLOCK,), 2166136261, tl.uint32)
        h = (h ^ (v & 0xFF)) * 16777619
        h = (h ^ ((v >> 8) & 0xFF)) * 16777619
        h = (h ^ ((v >> 16) & 0xFF)) * 16777619
        h = (h ^ (v >> 24)) * 16777619
        v = h
    tl.store(out_ptr + i.to(tl.int64), v, mask=mask)


def solve(inp, out, rounds, N):
    BLOCK = 1024
    hash_kernel[(triton.cdiv(N, BLOCK),)](inp, out, rounds, N, BLOCK=BLOCK)
