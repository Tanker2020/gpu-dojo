# This naive version is slower because it fully sorts all packed logits of a
# row with tl.sort and only then keeps the first k lanes, while the solution
# uses tl.topk(..., 8). It also uses a fixed 256-lane row tile, so a row with
# E = 64 sorts four times more lanes than it actually has.
import triton
import triton.language as tl

SENTINEL = tl.constexpr(-9223372036854775807 - 1)


@triton.jit
def pack_value_index(x, idx, E):
    u = x.to(tl.uint32, bitcast=True)
    key = tl.where(u >= 0x80000000, ~u, u + 0x80000000)
    signed = key.to(tl.int64) - 0x80000000
    return (signed << 32) | (E - 1 - idx).to(tl.int64)


@triton.jit
def unpack_value_index(p, E):
    signed = p >> 32
    key = (signed + 0x80000000).to(tl.uint32)
    u = tl.where(key >= 0x80000000, key - 0x80000000, ~key)
    x = u.to(tl.float32, bitcast=True)
    idx = E - 1 - (p & 0xffffffff)
    return x, idx.to(tl.int32)


@triton.jit
def moe_sort_kernel(logits_ptr, indices_ptr, weights_ptr, E, k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    x = tl.load(logits_ptr + row.to(tl.int64) * E + e, mask=valid, other=0.0)
    packed = tl.where(valid, pack_value_index(x, e, E), SENTINEL)
    ordered = tl.sort(packed, dim=0, descending=True)
    val, idx = unpack_value_index(ordered, E)
    keep = e < k
    mx = tl.max(tl.where(keep, val, -float("inf")), axis=0)
    ex = tl.exp(val - mx)
    den = tl.sum(tl.where(keep, ex, 0.0), axis=0)
    out = row.to(tl.int64) * k + e
    tl.store(indices_ptr + out, idx, mask=keep)
    tl.store(weights_ptr + out, ex / den, mask=keep)


def solve(logits, indices, weights, T, E, k):
    BLOCK = max(256, triton.next_power_of_2(E))
    moe_sort_kernel[(T,)](logits, indices, weights, E, k, BLOCK=BLOCK)
