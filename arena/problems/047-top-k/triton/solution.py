"""Top-k largest values.

input is float32 (N,), values is float32 (k,) and indices is int32 (k,); both
outputs start uninitialized. N and k are Python ints, 1 <= k <= 64 <= N.
values must be the k largest values in descending order. indices[i] must be a
valid, distinct index with input[indices[i]] == values[i]; with ties any
consistent set of indices is accepted (the smallest indices are the reference
choice). A test has only a few distinct values, so ties matter.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.topk/sort may compute the answer on the host.
"""
import torch
import triton
import triton.language as tl

K2 = 64
G = 128
SENTINEL = tl.constexpr(-9223372036854775807 - 1)


@triton.jit
def pack_value_index(x, idx, N):
    # Map the float bits to an unsigned key whose order is the float order,
    # then shift it into the high half of an int64. The low half is the
    # complement of the index, so equal values put the smaller index first.
    u = x.to(tl.uint32, bitcast=True)
    key = tl.where(u >= 0x80000000, ~u, u + 0x80000000)
    signed = key.to(tl.int64) - 0x80000000
    return (signed << 32) | (N - 1 - idx).to(tl.int64)


@triton.jit
def unpack_value_index(p, N):
    signed = p >> 32
    key = (signed + 0x80000000).to(tl.uint32)
    u = tl.where(key >= 0x80000000, key - 0x80000000, ~key)
    x = u.to(tl.float32, bitcast=True)
    idx = N - 1 - (p & 0xffffffff)
    return x, idx.to(tl.int32)


@triton.jit
def topk_stage1(input_ptr, cand_ptr, N, K: tl.constexpr, BLOCK: tl.constexpr, NG: tl.constexpr):
    pid = tl.program_id(0)
    chunk = tl.cdiv(N, NG)
    lo = pid * chunk
    hi = tl.minimum(lo + chunk, N)
    best = tl.full((K,), SENTINEL, tl.int64)
    for start in range(lo, hi, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hi
        x = tl.load(input_ptr + offs, mask=mask, other=0.0)
        p = tl.where(mask, pack_value_index(x, offs, N), SENTINEL)
        best = tl.topk(tl.cat(best, tl.topk(p, K)), K)
    tl.store(cand_ptr + pid * K + tl.arange(0, K), best)


@triton.jit
def topk_stage2(cand_ptr, values_ptr, indices_ptr, N, k, K: tl.constexpr, NG: tl.constexpr,
                BLOCK: tl.constexpr):
    best = tl.full((K,), SENTINEL, tl.int64)
    for start in range(0, NG * K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        p = tl.load(cand_ptr + offs)
        best = tl.topk(tl.cat(best, tl.topk(p, K)), K)
    val, idx = unpack_value_index(best, N)
    out = tl.arange(0, K)
    mask = out < k
    tl.store(values_ptr + out, val, mask=mask)
    tl.store(indices_ptr + out, idx, mask=mask)


def solve(input, values, indices, N, k):
    BLOCK = 1024
    cand = torch.empty((G * K2,), device=input.device, dtype=torch.int64)
    topk_stage1[(G,)](input, cand, N, K=K2, BLOCK=BLOCK, NG=G)
    topk_stage2[(1,)](cand, values, indices, N, k, K=K2, NG=G, BLOCK=512)
