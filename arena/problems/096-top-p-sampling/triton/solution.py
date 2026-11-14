"""Top-p (nucleus) sampling with the reference's exact integer rule.

w is float32 (B, V) row-major and holds non-negative integers (0 <= w <=
65,536, every row total S is in [1, 65,536]); u is float32 (B) and holds
multiples of 1/256 in [0, 1); p is a multiple of 1/256 in [0, 1]. tok is
int32 (B) and starts uninitialized; every tok[b] is checked exactly.
1 <= B <= 4,096, 1 <= V <= 131,072 and B*V <= 40,000,000.

Per row: order the tokens by weight descending, ties by index ascending; with
c_k the sum of the first k+1 weights, n is the smallest count with
c_{n-1} >= p*S and Nm = c_{n-1}; the answer is the token at the first k < n
with c_k > u*Nm (strictly greater). p can be 0 or 1, rows can be all-tied,
flat, or have a single non-zero token, and a zero weight is never sampled.

Everything is exact int32 arithmetic. With kp = round(256*p) and
ku = round(256*u), the two thresholds are

    tau1 = ceil(kp*S/256),      tau2 = floor(ku*Nm/256) + 1,

and "the first prefix whose cumulative sum reaches tau" is found without
sorting the row. That position lies in the group of tokens whose weight t* is
the smallest value with (mass of weights > t*) < tau; a 17-step binary search
over t in [0, 65,536] finds t*, then a scan adds the group's tokens in index
order and picks the ceil((tau - A)/t*)-th one, where A is the mass strictly
above t*. The row total is at most 65,536, so every product stays in int32.

Why not the packed-key per-row tl.sort: V reaches 131,072, and sorting an
int64 tile of that size inside one program is far past the register budget
(and the tile does not fit in shared memory either). The 17 exact integer
passes over the row are cheaper, and after the first pass each row is served
from L2. This is the Triton stand-in for the CUDA version's radix select:
Triton has no warp ballot/popc, but the integer thresholds and comparisons
are reproduced bit for bit.
"""
import triton
import triton.language as tl

BLOCK = 4096


@triton.jit
def row_total(w_ptr, base, V, BLOCK: tl.constexpr):
    # Exact integer total of the row (weights are integer-valued floats).
    total = V - V
    for start in range(0, V, BLOCK):
        off = start + tl.arange(0, BLOCK)
        m = off < V
        w = tl.load(w_ptr + base + off, mask=m, other=0.0).to(tl.int32)
        total += tl.sum(w, axis=0)
    return total


@triton.jit
def mass_above(w_ptr, base, V, t, BLOCK: tl.constexpr):
    # Exact sum of the weights strictly greater than t. t >= 0 and masked
    # lanes load 0.0, so they never pass w > t.
    acc = V - V
    for start in range(0, V, BLOCK):
        off = start + tl.arange(0, BLOCK)
        m = off < V
        w = tl.load(w_ptr + base + off, mask=m, other=0.0).to(tl.int32)
        acc += tl.sum(tl.where(w > t, w, 0), axis=0)
    return acc


@triton.jit
def select_value(w_ptr, base, V, tau, BLOCK: tl.constexpr):
    # Smallest t in [0, 65536] with mass(weight > t) < tau (tau >= 1).
    # mass(weight > t) is non-increasing in t and is 0 at t = 65536, so the
    # predicate is monotone and lower_bound is well defined.
    lo = tau - tau
    hi = tau - tau + 65536
    for _ in range(17):
        mid = (lo + hi) >> 1
        mg = mass_above(w_ptr, base, V, mid, BLOCK)
        above = mg < tau
        hi = tl.where(above, mid, hi)
        lo = tl.where(above, lo, mid + 1)
    return lo


@triton.jit(do_not_specialize=["B", "V"])
def topp_kernel(w_ptr, u_ptr, tok_ptr, B, V, p, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * V

    # Exact thresholds from the row total.
    S = row_total(w_ptr, base, V, BLOCK)
    kp = (p * 256.0).to(tl.int32)
    tau1 = (kp * S + 255) // 256          # ceil(p * S)
    # p == 0 -> tau1 == 0; clamping to 1 keeps the top token and gives the
    # same nucleus mass (mass above the maximum weight is 0).
    tau1 = tl.maximum(tau1, 1)
    t1 = select_value(w_ptr, base, V, tau1, BLOCK)
    A1 = mass_above(w_ptr, base, V, t1, BLOCK)
    t1c = tl.maximum(t1, 1)
    j1 = (tau1 - A1 + t1c - 1) // t1c     # ceil((tau1 - A1) / t1)
    Nm = A1 + j1 * t1                     # mass of the nucleus

    uu = tl.load(u_ptr + row, mask=row < B, other=0.0)
    ku = (uu * 256.0).to(tl.int32)
    tau2 = (ku * Nm) // 256 + 1           # floor(u * Nm) + 1 (strict >)
    t2 = select_value(w_ptr, base, V, tau2, BLOCK)
    A2 = mass_above(w_ptr, base, V, t2, BLOCK)
    t2c = tl.maximum(t2, 1)
    j2 = (tau2 - A2 + t2c - 1) // t2c

    # Answer = the j2-th token (1-based, index ascending) whose weight is t2.
    res = V - V - 1
    seen = V - V
    for start in range(0, V, BLOCK):
        off = start + tl.arange(0, BLOCK)
        m = off < V
        w = tl.load(w_ptr + base + off, mask=m, other=0.0).to(tl.int32)
        eq = m & (w == t2)
        pref = tl.cumsum(eq.to(tl.int32), axis=0)
        hit = eq & (seen + pref == j2)
        res = tl.maximum(res, tl.max(tl.where(hit, off, -1), axis=0))
        seen += tl.sum(eq.to(tl.int32), axis=0)

    # The generator's 60k cap can leave an all-zero row; the reference then
    # keeps the first sorted index (0).
    tl.store(tok_ptr + row, tl.where(S > 0, res, 0), mask=row < B)


@triton.jit
def greedy_kernel(w_ptr, tok_ptr, B, V, BLOCK: tl.constexpr):
    # p == 0: the nucleus is the single top token (lowest index on ties).
    row = tl.program_id(0)
    base = row.to(tl.int64) * V
    best = -1.0
    best_idx = V
    for start in range(0, V, BLOCK):
        off = start + tl.arange(0, BLOCK)
        m = off < V
        w = tl.load(w_ptr + base + off, mask=m, other=-1.0)
        tile_max = tl.max(tl.where(m, w, -1.0), axis=0)
        tile_idx = tl.min(tl.where(m & (w == tile_max), off, V), axis=0)
        better = tile_max > best
        tied = tile_max == best
        best = tl.maximum(best, tile_max)
        best_idx = tl.where(better, tile_idx,
                            tl.where(tied, tl.minimum(best_idx, tile_idx), best_idx))
    tl.store(tok_ptr + row, best_idx, mask=row < B)


def solve(w, u, tok, B, V, p):
    if p == 0.0:
        greedy_kernel[(B,)](w, tok, B, V, BLOCK=BLOCK, num_warps=8)
        return
    topp_kernel[(B,)](w, u, tok, B, V, p, BLOCK=BLOCK, num_warps=8)
