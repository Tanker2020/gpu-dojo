// CPU reference: per-row KL(P || Q) in double, terms with P == 0 are skipped.
inline void reference(const float* P, const float* Q, float* out, int N, int C) {
    for (int i = 0; i < N; ++i) {
        double s = 0;
        for (int j = 0; j < C; ++j) {
            double p = P[(size_t)i * C + j], q = Q[(size_t)i * C + j];
            if (p > 0) s += p * std::log(p / q);
        }
        out[i] = (float)s;
    }
}

// ---- custom generators (they fill P and Q, N*C entries each) -------------------------------------------------
// Fill one row with raw weights w >= 0 (cubes of uniforms: rather peaked), zero_p percent of them exactly 0.
inline void arena_kl_row(std::vector<float>& v, size_t base, int C, std::mt19937& rng, int zero_p, double floor_w) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> w(C);
    double sum = 0;
    for (int j = 0; j < C; ++j) {
        double x = u(rng);
        w[j] = ((int)(rng() % 100) < zero_p) ? 0.0 : x * x * x + floor_w;
        sum += w[j];
    }
    if (sum == 0) { w[(size_t)(rng() % (unsigned)C)] = 1.0; sum = 1.0; }
    for (int j = 0; j < C; ++j) v[base + j] = (float)(w[j] / sum);
}

// General random distributions: P has about 10% exact zeros; Q is strictly positive.
inline void gen_dists(Case& c, std::mt19937& rng) {
    size_t n = (size_t)c.N * c.C;
    c.P.assign(n, 0.f); c.Q.assign(n, 0.f);
    for (int i = 0; i < c.N; ++i) {
        arena_kl_row(c.P, (size_t)i * c.C, c.C, rng, 10, 0.0);
        arena_kl_row(c.Q, (size_t)i * c.C, c.C, rng, 0, 1e-3);
    }
}
// Q is an exact copy of P.
inline void gen_dists_equal(Case& c, std::mt19937& rng) {
    size_t n = (size_t)c.N * c.C;
    c.P.assign(n, 0.f);
    for (int i = 0; i < c.N; ++i) arena_kl_row(c.P, (size_t)i * c.C, c.C, rng, 20, 0.0);
    c.Q = c.P;
}
// P: about 97% exact zeros. Q: positive where P is positive, an exact 0 for about 3/4 of the entries where P is 0.
inline void gen_dists_sparse(Case& c, std::mt19937& rng) {
    size_t n = (size_t)c.N * c.C;
    c.P.assign(n, 0.f); c.Q.assign(n, 0.f);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int i = 0; i < c.N; ++i) {
        size_t b = (size_t)i * c.C;
        arena_kl_row(c.P, b, c.C, rng, 97, 0.0);
        std::vector<double> w(c.C);
        double sum = 0;
        for (int j = 0; j < c.C; ++j) {
            if (c.P[b + j] > 0) w[j] = 0.05 + u(rng);                       // Q > 0 wherever P > 0
            else w[j] = (rng() % 4 == 0) ? 0.1 * u(rng) : 0.0;              // elsewhere: often an exact 0 as well
            sum += w[j];
        }
        for (int j = 0; j < c.C; ++j) c.Q[b + j] = (float)(w[j] / sum);
    }
}
// P is almost one-hot (one entry near 1, the others tiny or 0); Q is a generic positive distribution.
inline void gen_dists_onehot(Case& c, std::mt19937& rng) {
    size_t n = (size_t)c.N * c.C;
    c.P.assign(n, 0.f); c.Q.assign(n, 0.f);
    for (int i = 0; i < c.N; ++i) {
        size_t b = (size_t)i * c.C;
        arena_kl_row(c.Q, b, c.C, rng, 0, 1e-2);
        int hot = (int)(rng() % (unsigned)c.C);
        for (int j = 0; j < c.C; ++j) c.P[b + j] = (j == hot) ? 1.0f : 0.0f;
        if (i % 2) { for (int j = 0; j < c.C; ++j) c.P[b + j] = 0.0f; c.P[b + hot] = 0.99f; c.P[b + (hot + 1) % c.C] += 0.01f; }
    }
}
