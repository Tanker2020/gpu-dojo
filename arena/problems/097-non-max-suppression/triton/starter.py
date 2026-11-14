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

With thr decoded from its float32 bits as thr = C / 2**s, the test
inter > thr*union is the exact int64 comparison (inter << s) > C*union (the
documented multiples of 1/16 reduce to 16*inter > kt*union). A union of 0
(two zero-area boxes) never suppresses, and a pair whose IoU equals thr
exactly is kept.

Suggested plan: sort (score descending, index ascending) with an int64 key
packed as (sortable score bits, N-1-index) using a global bitonic network
over a padded power-of-two buffer, gather the boxes into visit order, then
have one CTA run the greedy scan and mark suppressed later boxes.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.sort/topk may compute the answer on the host.
"""
import torch
import triton
import triton.language as tl

SENTINEL = tl.constexpr(-9223372036854775807 - 1)
BLOCK = 1024
SCAN_BLOCK = 2048


@triton.jit(do_not_specialize=["N", "P"])
def fill_keys_kernel(scores_ptr, keys_ptr, N, P, BLOCK: tl.constexpr):
    # TODO: for every slot p < P, pack the score of box p into a sortable
    # int64 key. Canonicalize -0.0 to +0.0, map the float bits with
    # key32 = bits >= 0x80000000 ? ~bits : bits + 0x80000000, make it signed
    # with key32 - 0x80000000, and put (N - 1 - p) in the low 32 bits so equal
    # scores tie by index. Slots p >= N get SENTINEL.
    pass


@triton.jit(do_not_specialize=["P", "j", "k", "shift"])
def bitonic_stage_kernel(keys_ptr, P, j, k, shift, BLOCK: tl.constexpr):
    # TODO: one compare-exchange stage. Pair p in [0, P/2) maps to
    # i = (p >> shift) << (shift + 1) | (p & (j - 1)) and partner i + j;
    # swap when (i & k) == 0 and a > b, or when (i & k) != 0 and a < b.
    pass


@triton.jit(do_not_specialize=["N", "P"])
def gather_kernel(keys_ptr, boxes_ptr, order_ptr, sb_ptr, N, P, BLOCK: tl.constexpr):
    # TODO: for visit position k < N read sorted slot P-1-k, recover the box
    # index idx = N - 1 - (key & 0xFFFFFFFF), write order[k] = idx, and copy
    # the four integer coordinates into the four int32 planes of sb.
    pass


@triton.jit(do_not_specialize=["N"])
def nms_scan_kernel(sb_ptr, order_ptr, sup_ptr, keep_ptr, count_ptr, N, thr,
                    BLOCK: tl.constexpr):
    # TODO: one CTA runs the greedy scan.
    #   1. decode thr's float32 bits as thr = C / 2**sh; zero the suppression
    #      flags; barrier.
    #   2. for k in visit order: load sup[k] (volatile); if still 0, append
    #      order[k] to keep, then walk j > k in BLOCK chunks, test
    #      (inter << sh) > C*union in int64, and set sup[j] = 1 where the box
    #      suppresses. Barrier after each visit position.
    #   3. write -1 over keep[cnt..N-1] and count[0] = cnt.
    pass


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
