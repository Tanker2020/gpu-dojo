// Host reference for 116: an undirected graph in CSR form (every edge appears in both adjacency lists; duplicates and self-loops allowed).
//   bfs_dist(src, dst): number of edges of a shortest path, -1 if dst is not reachable.   khop(src, k): vertices within <= k edges, src included.
// `ecc(src)` is the largest distance from src to a reachable vertex (the number of BFS levels that do any work).
// multi_*: 64 searches at a time with one 64-bit mask per vertex (used only by the large test; the tests compare it with plain BFS on a sample).
#include <cstdint>
#include <queue>
#include <vector>
struct RefGraph {
    int n = 0;
    std::vector<int> rp, ci;
    std::vector<int> bfs(int src) const {
        std::vector<int> d(n, -1);
        std::queue<int> q;
        d[src] = 0; q.push(src);
        while (!q.empty()) {
            int v = q.front(); q.pop();
            for (int e = rp[v]; e < rp[v + 1]; ++e) if (d[ci[e]] < 0) { d[ci[e]] = d[v] + 1; q.push(ci[e]); }
        }
        return d;
    }
    int ecc(const std::vector<int>& d) const { int m = 0; for (int x : d) m = std::max(m, x); return m; }
    // one group of <= 64 sources. dists[i] = dist(src[i], dst[i]) (if dst given), counts[i] = vertices within k hops (if k >= 0), depth[i] = ecc(src[i])
    void multi(const int* src, const int* dst, int c, int k, int* dists, int* counts, int* depth) const {
        std::vector<uint64_t> seen(n, 0), fr(n, 0), nx(n, 0);
        for (int i = 0; i < c; ++i) { fr[src[i]] |= 1ull << i; seen[src[i]] |= 1ull << i; }
        for (int i = 0; i < c; ++i) { if (dists) dists[i] = (dst && src[i] == dst[i]) ? 0 : -1; if (depth) depth[i] = 0; }
        for (int level = 1; level <= (k < 0 ? n : k) ; ++level) {
            uint64_t any = 0;
            for (int v = 0; v < n; ++v) {
                uint64_t a = 0;
                for (int e = rp[v]; e < rp[v + 1]; ++e) a |= fr[ci[e]];
                a &= ~seen[v]; nx[v] = a; seen[v] |= a; any |= a;
            }
            if (!any) break;
            for (int i = 0; i < c; ++i) if ((any >> i) & 1) { if (depth) depth[i] = level; if (dists && dst && dists[i] < 0 && ((seen[dst[i]] >> i) & 1)) dists[i] = level; }
            std::swap(fr, nx);
        }
        if (counts) for (int i = 0; i < c; ++i) counts[i] = 0;
        if (counts) for (int v = 0; v < n; ++v) for (uint64_t s = seen[v]; s; s &= s - 1) counts[__builtin_ctzll(s)]++;
    }
};
