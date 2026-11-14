// CPU reference: union-find over the edge list (undirected). Output: the smallest vertex number of the component of v.
inline int cc_find(std::vector<int>& p, int x) {
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
}
inline void reference(const int* eu, const int* ev, int* labels, int V, int E) {
    std::vector<int> p(V);
    for (int i = 0; i < V; ++i) p[i] = i;
    for (int e = 0; e < E; ++e) {
        int a = cc_find(p, eu[e]), b = cc_find(p, ev[e]);
        if (a == b) continue;
        if (a < b) p[b] = a; else p[a] = b;
    }
    for (int i = 0; i < V; ++i) labels[i] = cc_find(p, i);
}

// Custom checker: the labelling must be a relabelling of the true partition. Two vertices have the same label iff they are in the same component.
// Reports a merge (same label, different components) or a split (different labels, same component) with example vertices.
inline bool check_labels(const Case& c, std::string& msg) {
    const int V = c.V;
    std::unordered_map<int, int> g2e, e2g, g_first, e_first;     // got label -> expected component, expected component -> got label, first vertex seen
    g2e.reserve((size_t)V * 2); e2g.reserve((size_t)V * 2); g_first.reserve((size_t)V * 2); e_first.reserve((size_t)V * 2);
    for (int v = 0; v < V; ++v) {
        int g = c.labels_got[v], e = c.labels_exp[v];
        auto a = g2e.find(g);
        if (a == g2e.end()) { g2e[g] = e; g_first[g] = v; }
        else if (a->second != e) {
            char b[256];
            snprintf(b, sizeof b, "vertices %d and %d have the same label %d but are in different components (the true component of %d is the one containing vertex %d, of %d the one containing %d): two components were merged",
                     g_first[g], v, g, g_first[g], a->second, v, e);
            msg = b; return false;
        }
        auto d = e2g.find(e);
        if (d == e2g.end()) { e2g[e] = g; e_first[e] = v; }
        else if (d->second != g) {
            char b[256];
            snprintf(b, sizeof b, "vertices %d and %d are in the same component but have different labels (%d and %d): a component was split",
                     e_first[e], v, d->second, g);
            msg = b; return false;
        }
    }
    return true;
}

// Custom generators. All fill eu, ev (E edges, undirected: edge e joins eu[e] and ev[e]) and set E. Self-loops and duplicate edges are allowed.
//   rand_sparse   E = V/2 random edges (about the critical density: a mix of many tiny components and a few mid-size ones)
//   rand_dense    E = 2V random edges: one giant component plus isolated vertices
//   rand_giant    E = 2V random edges, V large (the benchmark)
//   path          the path 0 - 1 - 2 - ... - (V-1), edge i joins i and i+1, in order, orientation alternating: label propagation needs V rounds
//   path_shuf     the same path, edge list shuffled and orientations random
//   path_rev      the path with the vertex numbers reversed (V-1 at one end ... 0 at the other) listed from the high end
//   star          a hub vertex (V/3) joined to every other vertex
//   tiny          components of 1 to 4 vertices (random trees), consecutive vertex numbers shuffled: many tiny components
//   selfdup       small random multigraph: every vertex has a self-loop, every edge is repeated 1-4 times, E = about 3V + V loops
//   grid          W x H grid, W = floor(sqrt V), leftover vertices isolated
//   bridge        two paths 0..V/2-1 and V/2..V-1 (natural order) joined by ONE edge that comes last in the list
//   none          no edges
//   comps         about sqrt(V) cliques-ish groups: each group is a random tree over a random subset of the vertices, no edges between groups
inline void cc_gen(Case& c, std::mt19937& rng, int mode) {
    const int V = c.V;
    auto uni = [&](int n) { return (int)(rng() % (unsigned)n); };
    c.eu.clear(); c.ev.clear();
    auto edge = [&](int a, int b) { c.eu.push_back(a); c.ev.push_back(b); };
    switch (mode) {
        case 0: for (int e = 0; e < V / 2; ++e) edge(uni(V), uni(V)); break;
        case 1: for (int e = 0; e < 2 * V; ++e) edge(uni(V), uni(V)); break;
        case 2: for (int i = 0; i + 1 < V; ++i) { if (i & 1) edge(i + 1, i); else edge(i, i + 1); } break;
        case 3: { for (int i = 0; i + 1 < V; ++i) { if (uni(2)) edge(i + 1, i); else edge(i, i + 1); }
                  std::vector<int> o(c.eu.size()), a, b; for (size_t i = 0; i < o.size(); ++i) o[i] = (int)i;
                  std::shuffle(o.begin(), o.end(), rng);
                  for (int i : o) { a.push_back(c.eu[i]); b.push_back(c.ev[i]); }
                  c.eu = a; c.ev = b; break; }
        case 4: for (int i = V - 1; i > 0; --i) edge(i, i - 1); break;
        case 5: { int hub = V / 3; for (int v = 0; v < V; ++v) if (v != hub) { if (uni(2)) edge(hub, v); else edge(v, hub); } break; }
        case 6: { std::vector<int> p(V); for (int i = 0; i < V; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
                  int i = 0;
                  while (i < V) { int sz = std::min(V - i, 1 + uni(4));
                                  for (int j = 1; j < sz; ++j) edge(p[i + uni(j)], p[i + j]);
                                  i += sz; } break; }
        case 7: { for (int v = 0; v < V; ++v) edge(v, v);
                  int m = V * 3 / 2;
                  for (int e = 0; e < m; ++e) { int a = uni(V), b = uni(V), k = 1 + uni(4); for (int r = 0; r < k; ++r) edge(r & 1 ? b : a, r & 1 ? a : b); } break; }
        case 8: { int W = std::max(1, (int)std::sqrt((double)V)); while ((long long)(W + 1) * (W + 1) <= V) ++W;
                  int H = V / W;
                  for (int r = 0; r < H; ++r) for (int q = 0; q < W; ++q) { int v = r * W + q; if (q + 1 < W) edge(v, v + 1); if (r + 1 < H) edge(v, v + W); } break; }
        case 9: { int h = V / 2; for (int i = 0; i + 1 < h; ++i) edge(i, i + 1); for (int i = h; i + 1 < V; ++i) edge(i, i + 1); if (h >= 1 && h < V) edge(h - 1, h); break; }
        case 11: { std::vector<int> p(V); for (int i = 0; i < V; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
                   int g = std::max(1, (int)std::sqrt((double)V));
                   std::vector<int> start; for (int s = 0; s < g; ++s) start.push_back((int)((long long)V * s / g)); start.push_back(V);
                   for (int s = 0; s < g; ++s) { int lo = start[s], hi = start[s + 1]; for (int j = lo + 1; j < hi; ++j) edge(p[lo + uni(j - lo)], p[j]); } break; }
        default: break;
    }
    c.E = (int)c.eu.size();
}
inline void gen_cc_rand_sparse(Case& c, std::mt19937& r) { cc_gen(c, r, 0); }
inline void gen_cc_rand_dense(Case& c, std::mt19937& r)  { cc_gen(c, r, 1); }
inline void gen_cc_path(Case& c, std::mt19937& r)        { cc_gen(c, r, 2); }
inline void gen_cc_path_shuf(Case& c, std::mt19937& r)   { cc_gen(c, r, 3); }
inline void gen_cc_path_rev(Case& c, std::mt19937& r)    { cc_gen(c, r, 4); }
inline void gen_cc_star(Case& c, std::mt19937& r)        { cc_gen(c, r, 5); }
inline void gen_cc_tiny(Case& c, std::mt19937& r)        { cc_gen(c, r, 6); }
inline void gen_cc_selfdup(Case& c, std::mt19937& r)     { cc_gen(c, r, 7); }
inline void gen_cc_grid(Case& c, std::mt19937& r)        { cc_gen(c, r, 8); }
inline void gen_cc_bridge(Case& c, std::mt19937& r)      { cc_gen(c, r, 9); }
inline void gen_cc_none(Case& c, std::mt19937& r)        { cc_gen(c, r, 10); }
inline void gen_cc_comps(Case& c, std::mt19937& r)       { cc_gen(c, r, 11); }
