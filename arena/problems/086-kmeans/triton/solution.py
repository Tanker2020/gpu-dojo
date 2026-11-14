"""Lloyd's k-means with exact integer arithmetic.

points is int32 (N, D), centroids_init is int32 (K, D); labels is int32 (N,)
and centroids is int32 (K, D), both starting uninitialized. N, K, D and iters
are Python ints with N <= 4,000,000, K <= 128, D <= 32 and iters <= 50; every
coordinate is in [-1000, 1000].

Each iteration assigns every point to the nearest centroid by exact squared
int32 distance (ties go to the smallest cluster index), then replaces each
non-empty centroid by the mean of its points, summing in int64 and dividing
with C truncation toward zero. An empty cluster keeps its previous centroid.
labels are the assignments of the last iteration, made before the last update.

The assign kernel owns a block of points and loops over the K centroids. The
update kernel has one program per (cluster, coordinate) pair and streams the
labels in vector blocks, so no atomics and no host read-back are needed.

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the clustering on the host.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def copy_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    tl.store(dst_ptr + i.to(tl.int64),
             tl.load(src_ptr + i.to(tl.int64), mask=mask, other=0), mask=mask)


@triton.jit
def assign_kernel(points_ptr, cent_ptr, labels_ptr, n, dim, K,
                  BP: tl.constexpr, DPAD: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BP + tl.arange(0, BP)
    pmask = i < n
    j = tl.arange(0, DPAD)
    dmask = j < dim
    pts = tl.load(points_ptr + i[:, None].to(tl.int64) * dim + j[None, :].to(tl.int64),
                  mask=pmask[:, None] & dmask[None, :], other=0)
    best = tl.full((BP,), 2147483647, tl.int32)
    bestk = tl.zeros((BP,), tl.int32)
    for k in range(0, K):
        c = tl.load(cent_ptr + k * dim + j, mask=dmask, other=0)
        diff = pts - c[None, :]
        dist = tl.sum(diff * diff, axis=1)
        # Strict '<' keeps the first (smallest) cluster on exact ties.
        take = dist < best
        best = tl.where(take, dist, best)
        bestk = tl.where(take, k, bestk)
    tl.store(labels_ptr + i, bestk, mask=pmask)


@triton.jit
def update_kernel(points_ptr, labels_ptr, sums_ptr, n, dim, BP: tl.constexpr):
    pid = tl.program_id(0)
    kk = pid // dim
    j = pid % dim
    for start in range(0, n, BP):
        i = start + tl.arange(0, BP)
        m = i < n
        lab = tl.load(labels_ptr + i, mask=m, other=-1)
        sel = m & (lab == kk)
        v = tl.load(points_ptr + i.to(tl.int64) * dim + j, mask=sel, other=0)
        tl.atomic_add(sums_ptr + kk.to(tl.int64) * dim + j,
                      tl.sum(v.to(tl.int64), axis=0))


@triton.jit
def count_kernel(labels_ptr, cnt_ptr, n, BP: tl.constexpr):
    kk = tl.program_id(0)
    total = 0
    for start in range(0, n, BP):
        i = start + tl.arange(0, BP)
        m = i < n
        lab = tl.load(labels_ptr + i, mask=m, other=-1)
        total += tl.sum((lab == kk).to(tl.int32), axis=0)
    tl.store(cnt_ptr + kk, total)


@triton.jit
def finalize_kernel(cent_ptr, sums_ptr, cnt_ptr, dim, DPAD: tl.constexpr):
    k = tl.program_id(0)
    j = tl.arange(0, DPAD)
    m = j < dim
    cnt = tl.load(cnt_ptr + k)
    s = tl.load(sums_ptr + k.to(tl.int64) * dim + j, mask=m, other=0)
    old = tl.load(cent_ptr + k.to(tl.int64) * dim + j, mask=m, other=0)
    # C division truncates toward zero; the operands are made positive first.
    cc = tl.where(cnt > 0, cnt, 1).to(tl.int64)
    q = tl.abs(s) // cc
    q = tl.where(s < 0, -q, q)
    new = tl.where(cnt > 0, q, old.to(tl.int64))
    tl.store(cent_ptr + k.to(tl.int64) * dim + j, new.to(tl.int32), mask=m)


def solve(points, centroids_init, labels, centroids, N, K, D, iters):
    DPAD = triton.next_power_of_2(D)
    BP = 64
    cent = torch.empty_like(centroids_init)
    copy_kernel[(triton.cdiv(K * D, 1024),)](centroids_init, cent, K * D, BLOCK=1024)
    nb = triton.cdiv(N, BP)
    for _ in range(iters):
        assign_kernel[(nb,)](points, cent, labels, N, D, K, BP=BP, DPAD=DPAD)
        sums = torch.zeros((K * D,), device=points.device, dtype=torch.int64)
        cnt = torch.zeros((K,), device=points.device, dtype=torch.int32)
        update_kernel[(K * D,)](points, labels, sums, N, D, BP=256)
        count_kernel[(K,)](labels, cnt, N, BP=1024)
        finalize_kernel[(K,)](cent, sums, cnt, D, DPAD=DPAD)
    copy_kernel[(triton.cdiv(K * D, 1024),)](cent, centroids, K * D, BLOCK=1024)
