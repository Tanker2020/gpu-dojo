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
    # TODO: one program owns one token. Load its E logits, pack (logit, index)
    # so tl.topk orders equal logits by the smaller index, take the top K8
    # (K8 = 8, a power of two; mask lanes >= k), then normalize exp of the
    # selected logits after subtracting their maximum.
    pass


def solve(logits, indices, weights, T, E, k):
    K8 = 8
    BLOCK = max(K8, triton.next_power_of_2(E))
    moe_kernel[(T,)](logits, indices, weights, E, k, BLOCK=BLOCK, K8=K8)
