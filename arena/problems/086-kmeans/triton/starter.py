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

Rules: the answer must be computed by a @triton.jit kernel that you launch;
no torch operation may compute the clustering on the host.
"""
import triton
import triton.language as tl


@triton.jit
def copy_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    # TODO: vector copy of n int32 values.
    pass


@triton.jit
def assign_kernel(points_ptr, cent_ptr, labels_ptr, n, dim, K,
                  BP: tl.constexpr, DPAD: tl.constexpr):
    # TODO: one program owns BP points. Load their coordinates, loop k = 0..K-1,
    # compute exact int32 squared distances and keep the first strict minimum.
    pass


@triton.jit
def update_kernel(points_ptr, labels_ptr, sums_ptr, n, dim, BP: tl.constexpr):
    # TODO: one program per (cluster, coordinate); sum that coordinate over the
    # points whose label is the cluster, in int64. Atomic adds avoid a read-back.
    pass


@triton.jit
def count_kernel(labels_ptr, cnt_ptr, n, BP: tl.constexpr):
    # TODO: program id is the cluster; count the points with that label using
    # a block reduction.
    pass


@triton.jit
def finalize_kernel(cent_ptr, sums_ptr, cnt_ptr, dim, DPAD: tl.constexpr):
    # TODO: for each cluster, divide the int64 sums by the count with C
    # truncation toward zero; an empty cluster keeps its previous centroid.
    pass


def solve(points, centroids_init, labels, centroids, N, K, D, iters):
    import torch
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
