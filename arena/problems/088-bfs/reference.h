// CPU reference: breadth-first search from `source` over the directed CSR graph (queue; unreachable vertices stay -1).
inline void reference(const int* row_ptr, const int* col_idx, int* dist, int V, int E, int source) {
    (void)E;
    for (int v = 0; v < V; ++v) dist[v] = -1;
    std::vector<int> q;
    q.reserve(V);
    dist[source] = 0;
    q.push_back(source);
    for (size_t h = 0; h < q.size(); ++h) {
        int v = q[h];
        for (int e = row_ptr[v]; e < row_ptr[v + 1]; ++e) {
            int u = col_idx[e];
            if (dist[u] < 0) { dist[u] = dist[v] + 1; q.push_back(u); }
        }
    }
}

// Custom graph generators. Every generator sets c.E and fills row_ptr (V+1) and col_idx (E). `source` is a scalar of the test.
//   rand8     random directed graph, out-degree uniform in 0..16 (mean 8; the source gets at least 3 edges), targets uniform: duplicate edges and self-loops occur, the
//             diameter is tiny (a handful of levels) and the frontier reaches almost every vertex
//   rand1     the same with out-degree 0..2 (mean 1): many vertices are unreachable, many levels are small
//   dense     out-degree 0..4V (V small): lots of duplicate edges and self-loops
//   isolated  as rand8, but the source has NO out-edges
//   path      one long directed path starting at the source over 90% of the vertices (random labels), a self-loop on every vertex, every
//             third edge duplicated; the other 10% of the vertices form a second path that cannot be reached
//   grid      an undirected W x H grid (W = floor(sqrt(V)), H = V / W), both directions stored; leftover vertices are isolated
//   star      vertex V/2 is a hub: it has an edge to every other vertex, every other vertex has an edge back to the hub plus 1 random edge
//   bip       (source must be 0) the source points to m = (V-1)/3 vertices, each of which points to the same m other vertices: every vertex of
//             level 2 has m parents, so m threads try to discover it at about the same time
//   skew      power-law-like: 1% of the vertices have out-degree 1000..5999, the rest 0..9; targets are skewed to small ids
inline void arena_graph(Case& c, std::mt19937& rng, int mode) {
    const int V = c.V;
    auto uni = [&](int n) { return (int)(rng() % (unsigned)n); };
    c.row_ptr.assign(V + 1, 0);
    c.col_idx.clear();
    std::vector<int> pos, perm;                       // path: perm[i] = vertex at position i of the path, pos = inverse
    int W = 1, H = 1, L = 1;
    if (mode == 4) {
        perm.resize(V);
        for (int i = 0; i < V; ++i) perm[i] = i;
        std::swap(perm[0], perm[c.source]);
        std::shuffle(perm.begin() + 1, perm.end(), rng);
        pos.resize(V);
        for (int i = 0; i < V; ++i) pos[perm[i]] = i;
        L = std::max(1, (int)((long long)V * 9 / 10));
    }
    if (mode == 5) {
        W = std::max(1, (int)std::sqrt((double)V));
        while ((long long)(W + 1) * (W + 1) <= V) ++W;
        H = V / W;
    }
    for (int v = 0; v < V; ++v) {                     // vertex by vertex: append the out-neighbours of v
        switch (mode) {
            case 0: case 1: case 3: {
                int d = uni((mode == 1 ? 2 : 16) + 1);
                if (mode == 3 && v == c.source) d = 0;
                else if (v == c.source && d < 3) d = 3;      // do not start in a dead end: the search must go somewhere
                for (int k = 0; k < d; ++k) c.col_idx.push_back(uni(V));
                break;
            }
            case 2: { int d = uni(4 * V + 1); for (int k = 0; k < d; ++k) c.col_idx.push_back(uni(V)); break; }
            case 4: {
                int i = pos[v];
                c.col_idx.push_back(v);                                          // self-loop
                bool in_first = i < L;
                int nxt = i + 1;
                if ((in_first && nxt < L) || (!in_first && nxt < V)) {
                    c.col_idx.push_back(perm[nxt]);
                    if (i % 3 == 0) c.col_idx.push_back(perm[nxt]);              // duplicate edge
                }
                break;
            }
            case 5: {
                if (v >= W * H) break;                                           // leftover vertices stay isolated
                int r = v / W, q = v % W;
                if (q + 1 < W) c.col_idx.push_back(v + 1);
                if (q > 0) c.col_idx.push_back(v - 1);
                if (r + 1 < H) c.col_idx.push_back(v + W);
                if (r > 0) c.col_idx.push_back(v - W);
                break;
            }
            case 6: {
                int hub = V / 2;
                if (v == hub) { for (int u = 0; u < V; ++u) if (u != hub) c.col_idx.push_back(u); }
                else { c.col_idx.push_back(hub); c.col_idx.push_back(uni(V)); }
                break;
            }
            case 8: {                                          // bip: source -> m vertices -> the SAME m vertices -> nothing
                int m = (V - 1) / 3;
                if (v == 0) { for (int u = 1; u <= m; ++u) c.col_idx.push_back(u); }
                else if (v <= m) { for (int u = m + 1; u <= 2 * m; ++u) c.col_idx.push_back(u); }
                break;
            }
            case 7: {
                int d = (uni(100) == 0) ? 1000 + uni(5000) : uni(10);
                if (v == c.source && d < 3) d = 3;
                for (int k = 0; k < d; ++k) { double u = (double)(rng() >> 8) / 16777216.0; c.col_idx.push_back((int)((double)V * u * u * u)); }
                break;
            }
        }
        c.row_ptr[v + 1] = (int)c.col_idx.size();
    }
    c.E = (int)c.col_idx.size();
}
inline void gen_rand8(Case& c, std::mt19937& r)    { arena_graph(c, r, 0); }
inline void gen_rand1(Case& c, std::mt19937& r)    { arena_graph(c, r, 1); }
inline void gen_dense(Case& c, std::mt19937& r)    { arena_graph(c, r, 2); }
inline void gen_isolated(Case& c, std::mt19937& r) { arena_graph(c, r, 3); }
inline void gen_path(Case& c, std::mt19937& r)     { arena_graph(c, r, 4); }
inline void gen_grid(Case& c, std::mt19937& r)     { arena_graph(c, r, 5); }
inline void gen_star(Case& c, std::mt19937& r)     { arena_graph(c, r, 6); }
inline void gen_bip(Case& c, std::mt19937& r)      { arena_graph(c, r, 8); }
inline void gen_skew(Case& c, std::mt19937& r)     { arena_graph(c, r, 7); }
