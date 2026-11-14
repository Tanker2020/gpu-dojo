// CPU reference: exact range sums via double accumulation of a running prefix (integers, so exact).
inline void reference(const float* A, const int* L, const int* R, float* out, int N, int Q) {
    std::vector<double> P(N + 1, 0.0);
    for (int i = 0; i < N; ++i) P[i + 1] = P[i] + (double)A[i];
    for (int q = 0; q < Q; ++q) out[q] = L[q] > R[q] ? 0.0f : (float)(P[R[q] + 1] - P[L[q]]);
}

// Default query generator: about 10% empty (l > r), 10% single elements, 30% short (<= 64 elements), the rest
// uniformly random pairs; the ends l = 0 and r = N - 1 occur regularly. Fills both L and R.
inline void gen_queries(Case& c, std::mt19937& rng) {
    c.L.resize((size_t)c.Q); c.R.resize((size_t)c.Q);
    for (int q = 0; q < c.Q; ++q) {
        unsigned k = rng() % 20;
        int l, r;
        if (k < 2) {                                   // empty
            l = (int)(rng() % c.N); r = (int)(rng() % c.N);
            if (l < r) std::swap(l, r);
            if (l == r) { if (l > 0) --r; else if (c.N > 1) l = 1; }
        } else if (k < 4) {                            // single element
            l = r = (int)(rng() % c.N);
        } else if (k < 10) {                           // short
            l = (int)(rng() % c.N); r = std::min(c.N - 1, l + (int)(rng() % 64));
        } else {                                       // arbitrary pair, ends included now and then
            l = (int)(rng() % c.N); r = (int)(rng() % c.N);
            if (l > r) std::swap(l, r);
            if (k == 10) l = 0;
            if (k == 11) r = c.N - 1;
        }
        c.L[q] = l; c.R[q] = r;
    }
}
// Short queries only: length 1..1024.
inline void gen_short_queries(Case& c, std::mt19937& rng) {
    c.L.resize((size_t)c.Q); c.R.resize((size_t)c.Q);
    for (int q = 0; q < c.Q; ++q) {
        int l = (int)(rng() % c.N);
        c.L[q] = l; c.R[q] = std::min(c.N - 1, l + (int)(rng() % 1024));
    }
}
