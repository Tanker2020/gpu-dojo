"""Non-maximum suppression, naive quadratic version.

boxes is float32 (N, 4) with integer coordinates in [0, 512] (x1 <= x2,
y1 <= y2, zero-area boxes allowed); scores is float32 (N), finite, possibly
negative and with many ties. keep is int32 (N) and count is int32 (1), both
uninitialized. 1 <= N <= 32,768 and thr is a multiple of 1/16 in [0, 1]
(the examples also use thr = 0.3).

Visit order is score descending, ties by index ascending; a box is kept
unless an earlier KEPT box suppresses it, and a suppressed box suppresses
nothing. Box j suppresses i when inter > thr*union exactly. thr's float32
bits are decoded to thr = C / 2**sh, so the test is the exact int64
comparison (inter << sh) > C*union (and union == 0 never suppresses).
keep[0..count-1] are the kept indices in visit order, keep[count..N-1] = -1.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch.sort/topk may compute the answer on the host.
"""
# This naive version is slower because it never shares work. The visit rank of
# every box is recomputed from scratch with a full O(N^2) pass over the scores
# (the solution gets the same order from a bitonic sort of O(N log^2 N)
# comparisons), and the greedy loop then re-tests every box against EVERY
# earlier position, alive or not, instead of scanning only the positions that
# are still candidates once per kept box. The flag load also sits on the
# dependent path of every pair. The arithmetic is the same exact integer IoU.
import torch
import triton
import triton.language as tl

BLOCK = 1024
SCAN_BLOCK = 2048


@triton.jit(do_not_specialize=["N"])
def rank_kernel(scores_ptr, boxes_ptr, order_ptr, sb_ptr, N, BLOCK: tl.constexpr):
    # rank(i) = number of boxes that come before i in the visit order.
    i = tl.program_id(0)
    im = i < N
    si = tl.load(scores_ptr + i, mask=im, other=0.0)
    r = N - N
    for start in range(0, N, BLOCK):
        j = start + tl.arange(0, BLOCK)
        m = j < N
        sj = tl.load(scores_ptr + j, mask=m, other=0.0)
        before = m & ((sj > si) | ((sj == si) & (j < i)))
        r += tl.sum(before.to(tl.int32), axis=0)

    base = i.to(tl.int64) * 4
    x1 = tl.load(boxes_ptr + base + 0, mask=im, other=0.0).to(tl.int32)
    y1 = tl.load(boxes_ptr + base + 1, mask=im, other=0.0).to(tl.int32)
    x2 = tl.load(boxes_ptr + base + 2, mask=im, other=0.0).to(tl.int32)
    y2 = tl.load(boxes_ptr + base + 3, mask=im, other=0.0).to(tl.int32)
    tl.store(order_ptr + r, i, mask=im)
    tl.store(sb_ptr + r, x1, mask=im)
    tl.store(sb_ptr + N + r, y1, mask=im)
    tl.store(sb_ptr + 2 * N + r, x2, mask=im)
    tl.store(sb_ptr + 3 * N + r, y2, mask=im)


@triton.jit(do_not_specialize=["N"])
def greedy_kernel(sb_ptr, order_ptr, flag_ptr, keep_ptr, count_ptr, N, thr,
                  BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    # thr = C / 2**sh, decoded from its float32 bits (exact for every thr;
    # clamping sh at 43 is exact because then C*union < 2**43 <= inter << 43).
    tb = thr.to(tl.float32).to(tl.uint32, bitcast=True).to(tl.int32)
    te = (tb >> 23) & 255
    tm = tb & 0x7FFFFF
    tc = tl.where(te == 0, tm, tm + 0x800000)
    tsh = tl.minimum(150 - te, 43)
    c64 = tc.to(tl.int64)
    sh64 = tsh.to(tl.int64)

    for start in range(0, N, BLOCK):
        off = start + lane
        tl.store(flag_ptr + off, 0, mask=off < N)
    tl.debug_barrier()

    cnt = N - N
    for k in range(0, N):
        km = k < N
        x1 = tl.load(sb_ptr + k, mask=km, other=0)
        y1 = tl.load(sb_ptr + N + k, mask=km, other=0)
        x2 = tl.load(sb_ptr + 2 * N + k, mask=km, other=0)
        y2 = tl.load(sb_ptr + 3 * N + k, mask=km, other=0)
        ai = (x2 - x1) * (y2 - y1)

        # Straightforward quadratic test against every earlier position.
        sup = N - N
        j0 = k - k
        while j0 < k:
            j = j0 + lane
            mj = j < k
            alive = tl.load(flag_ptr + j, mask=mj, other=0, volatile=True) != 0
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
            supp = mj & alive & exact
            sup += tl.sum(supp.to(tl.int32), axis=0)
            j0 += BLOCK

        keepit = sup == 0
        idx = tl.load(order_ptr + k, mask=km, other=0)
        tl.store(keep_ptr + cnt, idx, mask=km & keepit)
        tl.store(flag_ptr + k, 1, mask=km & keepit)
        cnt += keepit.to(tl.int32)
        tl.debug_barrier()

    for start in range(0, N, BLOCK):
        off = start + lane
        tl.store(keep_ptr + off, -1, mask=(off < N) & (off >= cnt))
    tl.store(count_ptr, cnt, mask=N > 0)


def solve(boxes, scores, keep, count, N, thr):
    order = torch.empty((N,), device=boxes.device, dtype=torch.int32)
    sb = torch.empty((4 * N,), device=boxes.device, dtype=torch.int32)
    flag = torch.empty((N,), device=boxes.device, dtype=torch.int32)
    rank_kernel[(N,)](scores, boxes, order, sb, N, BLOCK=BLOCK)
    greedy_kernel[(1,)](sb, order, flag, keep, count, N, thr,
                        BLOCK=SCAN_BLOCK, num_warps=8)
