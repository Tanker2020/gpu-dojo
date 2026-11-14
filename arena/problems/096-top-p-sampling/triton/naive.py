"""Top-p (nucleus) sampling, naive per-row full sort.

w is float32 (B, V) with integer weights (0 <= w <= 65,536, row totals in
[1, 65,536]); u is float32 (B) with multiples of 1/256 in [0, 1); p is a
multiple of 1/256 in [0, 1]. tok is int32 (B) and must receive, for every
row, the token chosen by the exact top-p rule (order by weight descending,
ties by index ascending; first prefix reaching p*S gives the nucleus mass Nm,
then the first prefix with cumulative sum strictly above u*Nm wins).
1 <= B <= 4,096, 1 <= V <= 131,072, B*V <= 40,000,000. tok is exact.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.sort/topk/cumsum may compute the answer on the host.
"""
# This naive version is slower because it materializes a full per-row sort
# before doing anything else. Every row is padded to P = next_power_of_2(V)
# int64 keys and sorted by a global bitonic network: log2(P)*(log2(P)+1)/2
# compare-exchange kernel launches, each sweeping 2*B*P int64 values (50-80 GB
# of traffic for a large test). Only then does one program per row walk
# the sorted row twice with a scalar load per position to find the two
# thresholds. The solution never sorts: it locates each threshold with 17
# integer mass passes (about 6 GB for the same test) and scans the row once.
import torch
import triton
import triton.language as tl

# Larger than any real key: (65536 - w) << 32 | index has the high part in
# [0, 65536], so every padded lane sorts behind every real token.
SENTINEL = tl.constexpr(0x7FFFFFFFFFFFFFFF)
BLOCK = 1024


@triton.jit(do_not_specialize=["B", "V", "P"])
def fill_keys_kernel(w_ptr, keys_ptr, B, V, P, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = p < P
    inside = p < V
    w = tl.load(w_ptr + row.to(tl.int64) * V + p, mask=valid & inside, other=0.0).to(tl.int32)
    # Ascending key = weight descending (65536 - w) then index ascending.
    key = ((65536 - w).to(tl.int64) << 32) | p.to(tl.int64)
    key = tl.where(inside, key, SENTINEL)
    tl.store(keys_ptr + row.to(tl.int64) * P + p, key, mask=valid)


@triton.jit(do_not_specialize=["P", "j", "k", "shift"])
def bitonic_stage_kernel(keys_ptr, P, j, k, shift, BLOCK: tl.constexpr):
    # One compare-exchange stage of the bitonic network for one row segment.
    # Pair p maps to i = (p // j) * 2j + (p % j), partner i + j; the pair is
    # ascending when (i & k) == 0 and descending otherwise.
    row = tl.program_id(1)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < (P >> 1)
    low = p & (j - 1)
    i = ((p >> shift) << (shift + 1)) | low
    partner = i + j
    base = row.to(tl.int64) * P
    a = tl.load(keys_ptr + base + i, mask=m, other=0)
    b = tl.load(keys_ptr + base + partner, mask=m, other=0)
    asc = (i & k) == 0
    swap = tl.where(asc, a > b, a < b)
    tl.store(keys_ptr + base + i, tl.where(swap, b, a), mask=m)
    tl.store(keys_ptr + base + partner, tl.where(swap, a, b), mask=m)


@triton.jit(do_not_specialize=["B", "V", "P"])
def pick_kernel(keys_ptr, u_ptr, tok_ptr, B, V, P, p, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * P

    # Row total of the sorted row (padding is never read: positions < V).
    S = V - V
    for start in range(0, V, BLOCK):
        off = start + tl.arange(0, BLOCK)
        m = off < V
        key = tl.load(keys_ptr + base + off, mask=m, other=SENTINEL)
        w = tl.where(m, 65536 - (key >> 32).to(tl.int32), 0)
        S += tl.sum(w, axis=0)

    kp = (p * 256.0).to(tl.int32)
    tau1 = (kp * S + 255) // 256
    tau1 = tl.maximum(tau1, 1)          # p == 0 keeps the top token only

    # Scalar walk over the sorted prefix: the first cumulative sum >= tau1.
    cum = V - V
    Nm = V - V
    for k in range(0, V):
        key = tl.load(keys_ptr + base + k, mask=k < V, other=SENTINEL)
        w = 65536 - (key >> 32).to(tl.int32)
        cum += w
        first = (Nm == 0) & (cum >= tau1)
        Nm = tl.where(first, cum, Nm)

    uu = tl.load(u_ptr + row, mask=row < B, other=0.0)
    ku = (uu * 256.0).to(tl.int32)
    tau2 = (ku * Nm) // 256 + 1

    # Scalar walk again: first cumulative sum strictly above u*Nm.
    cum = V - V
    found = V - V
    res = V - V
    for k in range(0, V):
        key = tl.load(keys_ptr + base + k, mask=k < V, other=SENTINEL)
        w = 65536 - (key >> 32).to(tl.int32)
        idx = (key & 0xFFFFFFFF).to(tl.int32)
        cum += w
        take = (found == 0) & (cum >= tau2)
        res = tl.where(take, idx, res)
        found = tl.where(take, 1, found)

    tl.store(tok_ptr + row, res, mask=row < B)


def solve(w, u, tok, B, V, p):
    P = triton.next_power_of_2(V)
    keys = torch.empty((B * P,), device=w.device, dtype=torch.int64)
    fill_keys_kernel[(triton.cdiv(P, BLOCK), B)](w, keys, B, V, P, BLOCK=BLOCK)
    k = 2
    shift = 1
    while k <= P:
        j = k >> 1
        jshift = shift - 1
        nblk = triton.cdiv(P // 2, BLOCK)
        while j > 0:
            bitonic_stage_kernel[(nblk, B)](keys, P, j, k, jshift, BLOCK=BLOCK)
            j >>= 1
            jshift -= 1
        k <<= 1
        shift += 1
    pick_kernel[(B,)](keys, u, tok, B, V, P, p, BLOCK=BLOCK)
