"""Non-maximum suppression (exact greedy NMS).

boxes is float32 (N, 4) row-major with integer coordinates in [0, 512],
x1 <= x2 and y1 <= y2 (zero width, zero height and zero-area boxes occur);
scores is float32 (N), finite (no NaN), possibly negative and with many
ties. keep is int32 (N) and count is int32 (1); both start uninitialized.
1 <= N <= 32,768 and thr is documented as a multiple of 1/16 in [0, 1]
(the examples also include thr = 0.3, so the exact float32 value matters).

Visit order is score descending, ties by index ascending. A box is kept
unless an earlier **kept** box suppresses it; a suppressed box suppresses
nothing. Box j suppresses i when inter > thr*union, where
area(b) = (x2-x1)*(y2-y1), inter = max(0, min(x2)-max(x1)) *
max(0, min(y2)-max(y1)) and union = area_i + area_j - inter. keep[0..count-1]
are the kept indices in visit order and keep[count..N-1] are -1; count[0] is
the number kept. Every output is checked exactly.

All comparisons are exact. thr's float32 bits are decoded into an integer
significand C and a shift s with thr = C / 2**s (normal and subnormal
values, including thr = 0 and thr = 1), so the test is the int64 comparison

    (inter << s) > C * union,

which is exact for every float32 thr. For the documented multiples of 1/16
it reduces to 16*inter > kt*union with kt = thr*16, and it also reproduces
the example's thr = 0.3 exactly. A union of 0 (two zero-area boxes) never
suppresses. Ties and duplicates are therefore decided by the visit order
alone.

Implementation:
  1. pack (sortable score bits, N-1-index) into one int64 key and sort the
     padded P = next_power_of_2(N) buffer with a global bitonic network
     (log2(P)*(log2(P)+1)/2 compare-exchange kernel launches). Ascending key
     order, read backwards over the valid tail, is score descending and
     index ascending inside a tie group.
  2. gather the boxes into visit order and convert the coordinates to int32.
  3. one CTA performs the greedy scan: at visit position k it keeps the box
     when its suppression flag is still 0 and then marks every later position
     whose exact integer IoU test it suppresses. The N^2/2 pairwise tests are
     vectorized in BLOCK-wide chunks; only the visit order itself is serial.

This is the Triton version of the CUDA bitmask scheme: Triton has no
ballot/popc, so the pairwise tests are a dense scan instead of 64-bit words.
"""
import torch
import triton
import triton.language as tl

SENTINEL = tl.constexpr(-9223372036854775807 - 1)
BLOCK = 1024
SCAN_BLOCK = 2048


@triton.jit(do_not_specialize=["N", "P"])
def fill_keys_kernel(scores_ptr, keys_ptr, N, P, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = p < P
    real = p < N
    s = tl.load(scores_ptr + p, mask=valid & real, other=0.0)
    # Work on the raw float bits in int64: zero-extended, so no uint32/int32
    # promotion surprises. -0.0 compares equal to +0.0 as a float, so remap
    # 0x80000000 to 0; equal scores must tie by index.
    raw = s.to(tl.uint32, bitcast=True).to(tl.int64)
    raw = tl.where(raw == 0x80000000, 0, raw)
    # Monotone map of the IEEE bits: negative floats complement, the rest set
    # the top bit. Then subtract 2^31 so the int64 key sorts like the value.
    key32 = tl.where(raw >= 0x80000000, 0xFFFFFFFF - raw, raw + 0x80000000)
    signed = key32 - 0x80000000
    low = (N - 1 - p).to(tl.int64)
    key = tl.where(real, (signed << 32) | low, SENTINEL)
    tl.store(keys_ptr + p, key, mask=valid)


@triton.jit(do_not_specialize=["P", "j", "k", "shift"])
def bitonic_stage_kernel(keys_ptr, P, j, k, shift, BLOCK: tl.constexpr):
    # One compare-exchange stage of the bitonic network. Pair p maps to
    # i = (p // j) * 2j + (p % j) and partner i + j; the pair is ascending
    # when (i & k) == 0 and descending otherwise.
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < (P >> 1)
    low = p & (j - 1)
    i = ((p >> shift) << (shift + 1)) | low
    partner = i + j
    a = tl.load(keys_ptr + i, mask=m, other=0)
    b = tl.load(keys_ptr + partner, mask=m, other=0)
    asc = (i & k) == 0
    swap = tl.where(asc, a > b, a < b)
    tl.store(keys_ptr + i, tl.where(swap, b, a), mask=m)
    tl.store(keys_ptr + partner, tl.where(swap, a, b), mask=m)


@triton.jit(do_not_specialize=["N", "P"])
def gather_kernel(keys_ptr, boxes_ptr, order_ptr, sb_ptr, N, P, BLOCK: tl.constexpr):
    # Visit position k reads sorted slot P-1-k (padding sits at the low end).
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = k < N
    key = tl.load(keys_ptr + (P - 1 - k), mask=m, other=0)
    idx = (N - 1 - (key & 0xFFFFFFFF)).to(tl.int32)
    tl.store(order_ptr + k, idx, mask=m)
    base = idx.to(tl.int64) * 4
    x1 = tl.load(boxes_ptr + base + 0, mask=m, other=0.0).to(tl.int32)
    y1 = tl.load(boxes_ptr + base + 1, mask=m, other=0.0).to(tl.int32)
    x2 = tl.load(boxes_ptr + base + 2, mask=m, other=0.0).to(tl.int32)
    y2 = tl.load(boxes_ptr + base + 3, mask=m, other=0.0).to(tl.int32)
    # Four coordinate planes: the scan then loads them fully coalesced.
    tl.store(sb_ptr + k, x1, mask=m)
    tl.store(sb_ptr + N + k, y1, mask=m)
    tl.store(sb_ptr + 2 * N + k, x2, mask=m)
    tl.store(sb_ptr + 3 * N + k, y2, mask=m)


@triton.jit(do_not_specialize=["N"])
def nms_scan_kernel(sb_ptr, order_ptr, sup_ptr, keep_ptr, count_ptr, N, thr,
                    BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)

    # No box is suppressed yet.
    for start in range(0, N, BLOCK):
        off = start + lane
        tl.store(sup_ptr + off, 0, mask=off < N)
    tl.debug_barrier()

    # Decode thr = C / 2**sh exactly from its float32 bits. C*union < 2**43
    # and inter << sh < 2**62, so the comparison fits int64; clamping sh at 43
    # is exact for very small thr because then C*union < 2**43 <= inter << 43
    # for every inter >= 1.
    tb = thr.to(tl.float32).to(tl.uint32, bitcast=True).to(tl.int32)
    te = (tb >> 23) & 255
    tm = tb & 0x7FFFFF
    tc = tl.where(te == 0, tm, tm + 0x800000)
    tsh = tl.minimum(150 - te, 43)
    c64 = tc.to(tl.int64)
    sh64 = tsh.to(tl.int64)
    cnt = N - N
    for k in range(0, N):
        km = k < N
        flag = tl.load(sup_ptr + k, mask=km, other=1, volatile=True)
        keepit = flag == 0
        x1 = tl.load(sb_ptr + k, mask=km, other=0)
        y1 = tl.load(sb_ptr + N + k, mask=km, other=0)
        x2 = tl.load(sb_ptr + 2 * N + k, mask=km, other=0)
        y2 = tl.load(sb_ptr + 3 * N + k, mask=km, other=0)
        ai = (x2 - x1) * (y2 - y1)
        idx = tl.load(order_ptr + k, mask=km, other=0)
        tl.store(keep_ptr + cnt, idx, mask=km & keepit)
        cnt += keepit.to(tl.int32)

        # Every later position that this kept box suppresses is marked; the
        # while body is skipped entirely when k was already suppressed.
        j0 = k + 1
        while keepit & (j0 < N):
            j = j0 + lane
            mj = j < N
            bx1 = tl.load(sb_ptr + j, mask=mj, other=0)
            by1 = tl.load(sb_ptr + N + j, mask=mj, other=0)
            bx2 = tl.load(sb_ptr + 2 * N + j, mask=mj, other=0)
            by2 = tl.load(sb_ptr + 3 * N + j, mask=mj, other=0)
            w = tl.maximum(tl.minimum(x2, bx2) - tl.maximum(x1, bx1), 0)
            h = tl.maximum(tl.minimum(y2, by2) - tl.maximum(y1, by1), 0)
            inter = w * h
            aj = (bx2 - bx1) * (by2 - by1)
            union = ai + aj - inter
            exact = (inter.to(tl.int64) << sh64) > (c64 * union.to(tl.int64))
            tl.store(sup_ptr + j, 1, mask=mj & exact)
            j0 += BLOCK
        tl.debug_barrier()

    # Fully write the output: kept indices first, then -1.
    for start in range(0, N, BLOCK):
        off = start + lane
        tl.store(keep_ptr + off, -1, mask=(off < N) & (off >= cnt))
    tl.store(count_ptr, cnt, mask=N > 0)


def solve(boxes, scores, keep, count, N, thr):
    P = triton.next_power_of_2(N)
    keys = torch.empty((P,), device=boxes.device, dtype=torch.int64)
    order = torch.empty((N,), device=boxes.device, dtype=torch.int32)
    sb = torch.empty((4 * N,), device=boxes.device, dtype=torch.int32)
    sup = torch.empty((N,), device=boxes.device, dtype=torch.int32)

    fill_keys_kernel[(triton.cdiv(P, BLOCK),)](scores, keys, N, P, BLOCK=BLOCK)
    k = 2
    shift = 1
    while k <= P:
        j = k >> 1
        jshift = shift - 1
        nblk = triton.cdiv(P // 2, BLOCK)
        while j > 0:
            bitonic_stage_kernel[(nblk,)](keys, P, j, k, jshift, BLOCK=BLOCK)
            j >>= 1
            jshift -= 1
        k <<= 1
        shift += 1
    gather_kernel[(triton.cdiv(N, BLOCK),)](keys, boxes, order, sb, N, P, BLOCK=BLOCK)
    nms_scan_kernel[(1,)](sb, order, sup, keep, count, N, thr,
                          BLOCK=SCAN_BLOCK, num_warps=8)
