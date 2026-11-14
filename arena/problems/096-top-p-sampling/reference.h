// CPU reference for top-p (nucleus) sampling with an exact, summation-order-free rule.
// Per row: the weights are non-negative integers (stored as float) with row total S in [1, 65536]; p and u are multiples of 1/256.
//   1. order the tokens by (weight descending, index ascending); c_k is the sum of the first k+1 weights in that order;
//   2. n = the smallest count with c_{n-1} >= p * S  (n >= 1); the nucleus mass is Nm = c_{n-1};
//   3. the sampled token is the first position k < n with c_k > u * Nm (strictly greater), i.e. inverse-CDF sampling from the nucleus.
// All sums are integers and p*S, u*Nm are products of a multiple of 1/256 with an integer <= 2^16, so everything is exact in float and double.
inline void reference(const float* w, const float* u, int* tok, int B, int V, float p) {
    std::vector<int> idx(V);
    for (int b = 0; b < B; ++b) {
        const float* row = w + (size_t)b * V;
        for (int i = 0; i < V; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int c) { return row[a] > row[c] || (row[a] == row[c] && a < c); });
        long long S = 0;
        for (int i = 0; i < V; ++i) S += (long long)row[i];
        const double T1 = (double)p * (double)S;
        long long c = 0;
        int n = V;
        for (int k = 0; k < V; ++k) { c += (long long)row[idx[k]]; if ((double)c >= T1) { n = k + 1; break; } }
        const long long Nm = c;
        const double T2 = (double)u[b] * (double)Nm;
        c = 0;
        int out = idx[n - 1];
        for (int k = 0; k < n; ++k) { c += (long long)row[idx[k]]; if ((double)c > T2) { out = idx[k]; break; } }
        tok[b] = out;
    }
}

// ---- custom generators: fill w (B x V) and u (B), both multiples of 1/256 ------------------------------------------
// u: row 0 is 0, row 1 is 255/256, row 2 is 0.5, the rest are random k/256.
inline void topp_fill_u(Case& c, std::mt19937& rng) {
    c.u.resize(c.B);
    for (int b = 0; b < c.B; ++b) {
        int k = (b == 0) ? 0 : (b == 1) ? 255 : (b == 2) ? 128 : (int)(rng() % 256u);
        c.u[b] = (float)k / 256.0f;
    }
}
// one row of the given kind (total <= 65536)
//   0 zipf: w = floor(C / (rank + 1)) over a random permutation of the tokens (heavy head, a long run of ties at 1, 2, 3, ...)
//   1 flat: 20% of the tokens non-zero with weights 1..3 (V <= 90,000)
//   2 ones: every token has weight 1 (V <= 65536)
//   3 onehot: a single non-zero token with a random weight
//   4 levels: tokens with weights 12 / 4 / 4 / 1 / 0 chosen at random (V <= 15,000): ties at every cut
//   5 twoclass: two tokens with equal weights 32768
inline void topp_row(float* row, int V, int kind, std::mt19937& rng) {
    for (int i = 0; i < V; ++i) row[i] = 0.f;
    switch (kind) {
        case 0: {
            std::vector<int> perm(V);
            for (int i = 0; i < V; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            const int C = 5000;
            for (int r = 0; r < V && C / (r + 1) > 0; ++r) row[perm[r]] = (float)(C / (r + 1));
            break;
        }
        case 1: for (int i = 0; i < V; ++i) if (rng() % 100u < 20u) row[i] = (float)(1 + rng() % 3u); break;
        case 2: for (int i = 0; i < V; ++i) row[i] = 1.f; break;
        case 3: row[rng() % (unsigned)V] = (float)(1 + rng() % 65536u); break;
        case 4: for (int i = 0; i < V; ++i) { unsigned r = rng() % 5u; row[i] = r == 0 ? 12.f : r == 1 ? 4.f : r == 2 ? 4.f : r == 3 ? 1.f : 0.f; } row[V / 2] = 12.f; break;
        default: { int a = (int)(rng() % (unsigned)V), b2 = (int)(rng() % (unsigned)V); if (V >= 2) while (b2 == a) b2 = (int)(rng() % (unsigned)V); row[a] = 32768.f; if (V >= 2) row[b2] = 32768.f; else row[a] = 65536.f; break; }
    }
}
// keep the row total <= 60,000: weights after the point where the running total passes it are zeroed
inline void topp_cap(float* row, int V) {
    long long run = 0;
    for (int i = 0; i < V; ++i) { run += (long long)row[i]; if (run > 60000) row[i] = 0.f; }
}
inline void topp_gen(Case& c, std::mt19937& rng, const int* kinds, int nk) {
    c.w.resize((size_t)c.B * c.V);
    for (int b = 0; b < c.B; ++b) { topp_row(&c.w[(size_t)b * c.V], c.V, kinds[b % nk], rng); topp_cap(&c.w[(size_t)b * c.V], c.V); }
    topp_fill_u(c, rng);
}
inline void gen_topp_mixed(Case& c, std::mt19937& rng) { const int k[] = {0, 1, 4, 3, 5, 2}; topp_gen(c, rng, k, 6); }
inline void gen_topp_zipf(Case& c, std::mt19937& rng)  { const int k[] = {0}; topp_gen(c, rng, k, 1); }
inline void gen_topp_flat(Case& c, std::mt19937& rng)  { const int k[] = {1}; topp_gen(c, rng, k, 1); }
inline void gen_topp_levels(Case& c, std::mt19937& rng) { const int k[] = {4}; topp_gen(c, rng, k, 1); }
inline void gen_topp_onehot(Case& c, std::mt19937& rng) { const int k[] = {3}; topp_gen(c, rng, k, 1); }
// all-ones rows with u[b] = b / 256: the cut lands exactly on a cumulative sum for every row
inline void gen_topp_ramp(Case& c, std::mt19937& rng) {
    (void)rng;
    c.w.assign((size_t)c.B * c.V, 1.f);
    c.u.resize(c.B);
    for (int b = 0; b < c.B; ++b) c.u[b] = (float)(b % 256) / 256.0f;
}
