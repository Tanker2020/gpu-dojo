// CPU reference: Floyd-Warshall in 64-bit arithmetic with an explicit "no path" test (an INF entry is never extended).
// INF = 1,000,000,000 is the "no edge / no path" value, in the input and in the output.
#define FW_INF 1000000000
inline void reference(const int* W, int* D, int V) {
    std::vector<long long> d((size_t)V * V);
    for (size_t i = 0; i < d.size(); ++i) d[i] = W[i];
    for (int k = 0; k < V; ++k)
        for (int i = 0; i < V; ++i) {
            long long dik = d[(size_t)i * V + k];
            if (dik >= FW_INF) continue;
            for (int j = 0; j < V; ++j) {
                long long dkj = d[(size_t)k * V + j];
                if (dkj >= FW_INF) continue;
                if (dik + dkj < d[(size_t)i * V + j]) d[(size_t)i * V + j] = dik + dkj;
            }
        }
    for (size_t i = 0; i < d.size(); ++i) D[i] = (int)d[i];
}

// Custom generators. Each fills W (V*V ints, row-major, W[i*V+j] = weight of the edge i -> j) with W[i][i] = 0 and FW_INF where there is no edge.
// None of them has a negative cycle.
//   sparse      about 3 random out-edges per vertex, weights 1..100: asymmetric, many unreachable pairs
//   neg         about 4 out-edges per vertex with weights that are negative for many edges (a non-negative weight 0..100 plus a potential
//               h[i] - h[j], h in [-300, 300]: every cycle keeps its non-negative total, so there is no negative cycle)
//   dense_neg   the same with an edge for every pair with probability 0.9
//   dag         edges only from lower to higher vertex number (a DAG has no cycles at all), weights uniform in [-1000, 1000], about 5 per vertex:
//               vertex i can never reach a lower number, so half of the matrix stays INF while many negative weights are around
//   zero        every edge has weight 0 (each pair is an edge with probability 0.3): all reachable distances are 0
//   zero_full   every pair is an edge of weight 0
//   path_perm   one directed Hamiltonian path along a random permutation of the vertices, weight 1 each
//   path_rev    the path V-1 -> V-2 -> ... -> 0 (weights 1)
//   path_stride the path p(a) = a * S mod V (S coprime to V, S about 97): consecutive path vertices are far apart, in different tiles, and the
//               path wanders through the tiles in a scrambled order
//   cycle       the directed cycle i -> i+1 (weight 1) and the reverse edges i -> i-1 with weight 7: asymmetric
//   comps       three dense groups of vertices (positive weights) that cannot reach each other, plus every 10th vertex isolated
//   none        no edges at all
inline int fw_gcd(int a, int b) { return b ? fw_gcd(b, a % b) : a; }
inline void fw_gen(Case& c, std::mt19937& rng, int mode) {
    const int V = c.V;
    auto uni = [&](int n) { return (int)(rng() % (unsigned)n); };
    c.W.assign((size_t)V * V, FW_INF);
    auto& W = c.W;
    for (int i = 0; i < V; ++i) W[(size_t)i * V + i] = 0;
    auto edge = [&](int i, int j, int w) { if (i != j) W[(size_t)i * V + j] = w; };
    std::vector<int> h(V, 0);
    if (mode == 1 || mode == 2) for (int i = 0; i < V; ++i) h[i] = uni(601) - 300;
    switch (mode) {
        case 0: for (int i = 0; i < V; ++i) for (int e = 0; e < 3; ++e) edge(i, uni(V), 1 + uni(100)); break;
        case 1: for (int i = 0; i < V; ++i) for (int e = 0; e < 4; ++e) { int j = uni(V); if (j != i) edge(i, j, uni(101) + h[i] - h[j]); } break;
        case 2: for (int i = 0; i < V; ++i) for (int j = 0; j < V; ++j) if (i != j && uni(10) < 9) edge(i, j, uni(101) + h[i] - h[j]); break;
        case 3: for (int i = 0; i < V; ++i) for (int e = 0; e < 5; ++e) { int j = i + 1 + uni(std::max(1, V - i - 1)); if (j < V) edge(i, j, uni(2001) - 1000); } break;
        case 4: for (int i = 0; i < V; ++i) for (int j = 0; j < V; ++j) if (uni(10) < 3) edge(i, j, 0); break;
        case 5: for (int i = 0; i < V; ++i) for (int j = 0; j < V; ++j) edge(i, j, 0); break;
        case 6: { std::vector<int> p(V); for (int i = 0; i < V; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
                  for (int a = 0; a + 1 < V; ++a) edge(p[a], p[a + 1], 1); break; }
        case 7: for (int i = V - 1; i > 0; --i) edge(i, i - 1, 1); break;
        case 8: { int S = 97; while (fw_gcd(S, V) != 1) ++S;
                  for (int a = 0; a + 1 < V; ++a) edge((int)((long long)a * S % V), (int)((long long)(a + 1) * S % V), 1); break; }
        case 9: for (int i = 0; i < V; ++i) { edge(i, (i + 1) % V, 1); edge(i, (i + V - 1) % V, 7); } break;
        case 10: { int g = std::max(1, V / 3);
                   for (int i = 0; i < V; ++i) for (int j = 0; j < V; ++j) {
                       if (i % 10 == 9 || j % 10 == 9) continue;
                       if (std::min(i / g, 2) == std::min(j / g, 2) && uni(4) == 0) edge(i, j, 1 + uni(50));
                   } break; }
        default: break;
    }
}
inline void gen_fw_sparse(Case& c, std::mt19937& r)      { fw_gen(c, r, 0); }
inline void gen_fw_neg(Case& c, std::mt19937& r)         { fw_gen(c, r, 1); }
inline void gen_fw_dense_neg(Case& c, std::mt19937& r)   { fw_gen(c, r, 2); }
inline void gen_fw_dag(Case& c, std::mt19937& r)         { fw_gen(c, r, 3); }
inline void gen_fw_zero(Case& c, std::mt19937& r)        { fw_gen(c, r, 4); }
inline void gen_fw_zero_full(Case& c, std::mt19937& r)   { fw_gen(c, r, 5); }
inline void gen_fw_path_perm(Case& c, std::mt19937& r)   { fw_gen(c, r, 6); }
inline void gen_fw_path_rev(Case& c, std::mt19937& r)    { fw_gen(c, r, 7); }
inline void gen_fw_path_stride(Case& c, std::mt19937& r) { fw_gen(c, r, 8); }
inline void gen_fw_cycle(Case& c, std::mt19937& r)       { fw_gen(c, r, 9); }
inline void gen_fw_comps(Case& c, std::mt19937& r)       { fw_gen(c, r, 10); }
inline void gen_fw_none(Case& c, std::mt19937& r)        { fw_gen(c, r, 11); }
