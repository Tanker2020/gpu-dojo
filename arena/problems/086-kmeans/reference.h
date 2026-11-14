// CPU reference: Lloyd's k-means with INTEGER arithmetic, so every implementation gets bit-identical results.
//   points [N][D], centroids_init [K][D] (all coordinates in [-1000, 1000]).
//   Repeat `iters` times:
//     assign: label[i] = the cluster k minimizing sum_j (points[i][j] - c[k][j])^2 (exact integer arithmetic); ties go to the SMALLEST k.
//     update: for every cluster with at least one point, c[k][j] = (sum of points[i][j] over its points) / (its size), where the sum is a
//             64-bit integer and "/" is C integer division (truncates toward zero). A cluster with no points keeps its previous centroid.
//   Output: the centroids after the last update, and labels = the assignment made in the LAST iteration.
inline void reference(const int* points, const int* centroids_init, int* labels, int* centroids, int N, int K, int D, int iters) {
    std::vector<int> c(centroids_init, centroids_init + (size_t)K * D);
    std::vector<long long> sum((size_t)K * D);
    std::vector<long long> cnt(K);
    for (int it = 0; it < iters; ++it) {
        std::fill(sum.begin(), sum.end(), 0);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < N; ++i) {
            const int* p = points + (size_t)i * D;
            int best = 0;
            long long bd = -1;
            for (int k = 0; k < K; ++k) {
                long long dd = 0;
                for (int j = 0; j < D; ++j) { long long df = (long long)p[j] - c[(size_t)k * D + j]; dd += df * df; }
                if (bd < 0 || dd < bd) { bd = dd; best = k; }
            }
            labels[i] = best;
            cnt[best]++;
            for (int j = 0; j < D; ++j) sum[(size_t)best * D + j] += p[j];
        }
        for (int k = 0; k < K; ++k)
            if (cnt[k] > 0)
                for (int j = 0; j < D; ++j) c[(size_t)k * D + j] = (int)(sum[(size_t)k * D + j] / cnt[k]);
    }
    for (size_t i = 0; i < (size_t)K * D; ++i) centroids[i] = c[i];
}

// Custom generators. All fill `points` (N*D) and `centroids_init` (K*D).
//   blobs   K gaussian-ish blobs (noise +-60 around random centers), init = K random data points
//   dup     blobs, but init centroid 1 == init centroid 0 (ties on every point) and the last init centroid is far away (stays empty)
//   uniform points uniform in the whole cube [-1000, 1000]^D, init = K random data points: distances are large (up to 1.3e8) and
//           the gaps between the best and the second best centroid are sometimes smaller than float rounding
//   near    D = 32 points in the whole cube; centroid 0 = (1000, ..., 1000), centroid 1 = the same with coordinate 0 equal to 999: for half the
//           points the two squared distances (about 4e7) differ by exactly 1, below the spacing of a float at that size
//   huge    every coordinate is 999 or 1000, init centroid 0 = (1000,..), centroid 1 = (-1000,..): one cluster collects ~all points, so
//           its coordinate sum exceeds 2^31
inline void arena_km(Case& c, std::mt19937& rng, int mode) {
    const int N = c.N, K = c.K, D = c.D;
    c.points.resize((size_t)N * D);
    c.centroids_init.resize((size_t)K * D);
    auto rnd = [&](int lo, int hi) { return lo + (int)(rng() % (unsigned)(hi - lo + 1)); };
    if (mode == 4) {          // near: two centroids that differ by 1 in coordinate 0; half the points have coordinate 0 in {999, 1000}
        for (auto& v : c.points) v = rnd(-1000, 1000);
        for (int i = 0; i < N; ++i) if (rng() & 1u) c.points[(size_t)i * D] = 999 + (int)(rng() & 1u);
        for (int k = 0; k < K; ++k) for (int j = 0; j < D; ++j) c.centroids_init[(size_t)k * D + j] = (k < 2) ? ((k == 1 && j == 0) ? 999 : 1000) : rnd(-1000, 1000);
        return;
    }
    if (mode == 3) {
        for (auto& v : c.points) v = 999 + (int)(rng() & 1u);
        for (int k = 0; k < K; ++k) for (int j = 0; j < D; ++j) c.centroids_init[(size_t)k * D + j] = (k == 0) ? 1000 : (k == 1 ? -1000 : rnd(-1000, 1000));
        return;
    }
    if (mode == 2) {
        for (auto& v : c.points) v = rnd(-1000, 1000);
    } else {
        std::vector<int> ctr((size_t)K * D);
        for (auto& v : ctr) v = rnd(-800, 800);
        for (int i = 0; i < N; ++i) {
            int k = (int)(rng() % K);
            for (int j = 0; j < D; ++j) c.points[(size_t)i * D + j] = std::max(-1000, std::min(1000, ctr[(size_t)k * D + j] + rnd(-60, 60)));
        }
    }
    for (int k = 0; k < K; ++k) {
        int i = (int)(rng() % N);
        for (int j = 0; j < D; ++j) c.centroids_init[(size_t)k * D + j] = c.points[(size_t)i * D + j];
    }
    if (mode == 1 && K >= 3) {
        for (int j = 0; j < D; ++j) {
            c.centroids_init[(size_t)1 * D + j] = c.centroids_init[j];
            c.centroids_init[(size_t)(K - 1) * D + j] = 1000;
        }
    }
}
inline void gen_blobs(Case& c, std::mt19937& r)   { arena_km(c, r, 0); }
inline void gen_dup(Case& c, std::mt19937& r)     { arena_km(c, r, 1); }
inline void gen_uniform(Case& c, std::mt19937& r) { arena_km(c, r, 2); }
inline void gen_huge(Case& c, std::mt19937& r)    { arena_km(c, r, 3); }
inline void gen_near(Case& c, std::mt19937& r)    { arena_km(c, r, 4); }
