// CPU reference: out[idx[i]] += val[i] in double (out is in/out).
inline void reference(const int* idx, const float* val, float* out, int N, int M) {
    std::vector<double> acc(out, out + M);
    for (int i = 0; i < N; ++i) acc[idx[i]] += (double)val[i];
    for (int j = 0; j < M; ++j) out[j] = (float)acc[j];
}

// Float additions may happen in any order, so compare per bin against a bound proportional to the total magnitude
// that was added into the bin.
inline bool check_out(const Case& c, std::string& msg) {
    std::vector<double> mag(c.M);
    for (int j = 0; j < c.M; ++j) mag[j] = std::fabs((double)c.out[j]);
    for (int i = 0; i < c.N; ++i) mag[c.idx[i]] += std::fabs((double)c.val[i]);
    for (int j = 0; j < c.M; ++j) {
        double err = std::fabs((double)c.out_got[j] - (double)c.out_exp[j]);
        double lim = 2e-6 * mag[j] + 1e-6;
        if (!(err <= lim)) {
            char b[200];
            snprintf(b, sizeof b, "out[%d] = %.9g but the expected value is %.9g (allowed error %.3g for %.6g of added magnitude)",
                     j, (double)c.out_got[j], (double)c.out_exp[j], lim, mag[j]);
            msg = b; return false;
        }
    }
    return true;
}

// Default index generator: uniform over [0, M).
inline void gen_uniform_idx(Case& c, std::mt19937& rng) {
    c.idx.resize((size_t)c.N);
    for (int i = 0; i < c.N; ++i) c.idx[i] = (int)(rng() % (unsigned)c.M);
}
// Skewed index generator: 90% of the updates go to the first min(8, M) "hot" bins (spread over the array), the rest
// are uniform.
inline void gen_skew(Case& c, std::mt19937& rng) {
    c.idx.resize((size_t)c.N);
    int hot = std::min(8, c.M);
    for (int i = 0; i < c.N; ++i) {
        if (rng() % 10 != 0) c.idx[i] = (int)((long long)(rng() % (unsigned)hot) * (c.M / hot));
        else c.idx[i] = (int)(rng() % (unsigned)c.M);
    }
}
