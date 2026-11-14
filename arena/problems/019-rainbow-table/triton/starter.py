"""Iterated 32-bit FNV-1a hash.

input and out are uint32 CUDA tensors of N elements; rounds is a Python int
in [0,4096]. For each element apply H(v) `rounds` times, with 32-bit unsigned
wraparound: h=2166136261, then for k=0..3 h=(h XOR byte_k)*16777619.
rounds=0 copies the input. N <= 25,000,000 in tests.
Rules: compute with a @triton.jit kernel; no host tensor math.
"""
import triton
import triton.language as tl

@triton.jit
def hash_kernel(in_ptr, out_ptr, rounds, n, BLOCK: tl.constexpr):
    # TODO: keep v in a register and apply the four FNV-1a byte steps `rounds`
    # times. Use tl.uint32 so each multiply wraps modulo 2^32.
    pass


def solve(inp, out, rounds, N):
    BLOCK = 1024
    hash_kernel[(triton.cdiv(N, BLOCK),)](inp, out, rounds, N, BLOCK=BLOCK)
