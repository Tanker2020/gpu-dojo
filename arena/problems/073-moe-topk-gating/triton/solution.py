"""Mixture-of-Experts top-k gating.

logits is float32 (T, E); indices is int32 (T, k) and weights is float32
(T, k). Both outputs start uninitialized. T, E and k are Python ints with
1 <= T <= 4,194,304, 1 <= E <= 512, 1 <= k <= min(E, 8) and T*E <= 100M.
Logits are finite in [-1000, 1000].

For every token, pick the k largest logits in descending order (ties go to the
smaller expert index) and write the selected probabilities of a softmax over
just those k logits. Indices are exact; weights use atol 1e-6, rtol 1e-5.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.sort/topk/softmax may compute the answer on the host.
"""
import triton
import triton.language as tl

SENTINEL = tl.constexpr(-9223372036854775807 - 1)


@triton.jit
def pack_value_index(x, idx, E):
    # Float bits -> unsigned key with the same order, in the high half of an
    # int64. The low half is the complement of the index, so equal logits put
    # the smaller expert index first.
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
def moe_kernel(logits_ptr, indices_ptr, weights_ptr, E, k,
               BLOCK: tl.constexpr, K8: tl.constexpr):
    row = tl.program_id(0)
    e = tl.arange(0, BLOCK)
    valid = e < E
    x = tl.load(logits_ptr + row.to(tl.int64) * E + e, mask=valid, other=0.0)
    packed = tl.where(valid, pack_value_index(x, e, E), SENTINEL)
    # tl.topk needs a power-of-two k. k <= 8, so ask for 8 and mask the rest.
    best = tl.topk(packed, K8)
    val, idx = unpack_value_index(best, E)
    lane = tl.arange(0, K8)
    keep = lane < k
    mx = tl.max(tl.where(keep, val, -float("inf")), axis=0)
    ex = tl.exp(val - mx)
    den = tl.sum(tl.where(keep, ex, 0.0), axis=0)
    out = row.to(tl.int64) * k + lane
    tl.store(indices_ptr + out, idx, mask=keep)
    tl.store(weights_ptr + out, ex / den, mask=keep)


def solve(logits, indices, weights, T, E, k):
    K8 = 8
    BLOCK = max(K8, triton.next_power_of_2(E))
    moe_kernel[(T,)](logits, indices, weights, E, k, BLOCK=BLOCK, K8=K8)
