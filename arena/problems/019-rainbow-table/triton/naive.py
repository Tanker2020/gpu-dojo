# This naive version is slower because it launches one kernel per hash round.
# The whole array travels through DRAM once per round (up to 4096 times), while
# the solution keeps one element in a register for all rounds.
import triton
import triton.language as tl


@triton.jit
def copy_kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(in_ptr + i, mask=mask)
    tl.store(out_ptr + i, v, mask=mask)


@triton.jit
def hash_round_kernel(data_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    v = tl.load(data_ptr + i, mask=mask, other=0).to(tl.uint32)
    h = tl.full((BLOCK,), 2166136261, tl.uint32)
    h = (h ^ (v & 0xFF)) * 16777619
    h = (h ^ ((v >> 8) & 0xFF)) * 16777619
    h = (h ^ ((v >> 16) & 0xFF)) * 16777619
    h = (h ^ (v >> 24)) * 16777619
    tl.store(data_ptr + i, h, mask=mask)


def solve(inp, out, rounds, N):
    BLOCK = 1024
    grid = (triton.cdiv(N, BLOCK),)
    copy_kernel[grid](inp, out, N, BLOCK=BLOCK)
    for _ in range(rounds):
        hash_round_kernel[grid](out, N, BLOCK=BLOCK)
